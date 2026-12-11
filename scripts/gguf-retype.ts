// Rewrites a GGUF with chosen tensors converted to Q4_0, Q8_0 or NVFP4; everything else is copied byte for byte.
//
// NVFP4 follows the native Inkling-2 layout (NVIDIA ModelOpt): per 16 values an E4M3 scale, and per expert a
// global F32 scale amax/(6*448) stored as `<name>.scale` [n_expert]. ggml's own NVFP4 quantizer has no global
// scale, which leaves every block scale of these weights subnormal. Q4_0 and Q8_0 follow ggml's reference rounding.
// Sources may be F32, F16, BF16 or Q8_0; a tensor already of its target type is copied.
//
// Usage: node scripts/gguf-retype.ts <in.gguf> <out.gguf> --to <q4_0|q8_0|nvfp4>=<regex> [--to ...]
//   The first --to whose regex fully matches a tensor name applies.
import { closeSync, fstatSync, openSync, readSync, writeSync } from 'node:fs';
import { parseArgs } from 'node:util';

const T = { F32: 0, F16: 1, Q4_0: 2, Q8_0: 8, BF16: 30, NVFP4: 40 } as const;
const TARGETS = { q4_0: T.Q4_0, q8_0: T.Q8_0, nvfp4: T.NVFP4 } as const;
// [elements, bytes] per block of each type this script converts from or to
const BLOCK: Record<number, [number, number]> = { [T.F32]: [1, 4], [T.F16]: [1, 2], [T.BF16]: [1, 2], [T.Q8_0]: [32, 34], [T.Q4_0]: [32, 18], [T.NVFP4]: [64, 36] };

interface TensorInfo { name: string; dims: number[]; type: number; offset: number; bytes: number }

/** Header parse: raw KV bytes (copied verbatim), tensor infos with their byte sizes, and the data section start. */
function readHeader(fd: number, fileSize: number) {
  const buf = Buffer.alloc(64 << 20);
  const got = readSync(fd, buf, 0, buf.length, 0);
  let o = 0;
  const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };
  const SCALAR: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const skip = (t: number): void => {
    if (t === 8) { const n = u64(); o += n; } else if (t === 9) { const et = u32(), n = u64(); for (let i = 0; i < n; i++) skip(et); } else o += SCALAR[t];
  };
  if (buf.toString('ascii', 0, 4) !== 'GGUF') throw new Error('not a GGUF file');
  o = 4; const version = u32(); const nTensors = u64(), nKv = u64();
  const kvStart = o;
  let alignment = 32;
  for (let i = 0; i < nKv; i++) {
    const key = str(); const t = u32();
    if (key === 'general.alignment') alignment = buf.readUInt32LE(o);
    skip(t);
  }
  const kv = Buffer.from(buf.subarray(kvStart, o));
  const tensors: TensorInfo[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(); const nd = u32(); const dims = Array.from({ length: nd }, u64); const type = u32(); const offset = u64();
    tensors.push({ name, dims, type, offset, bytes: 0 });
  }
  if (o > got) throw new Error('header larger than 64 MiB');
  const dataStart = pad(o, alignment);
  // ggml requires data in info order, each tensor padded to the alignment; a tensor's size is the gap to the next.
  tensors.forEach((t, i) => {
    const end = i + 1 < tensors.length ? tensors[i + 1].offset : fileSize - dataStart;
    if (end < t.offset) throw new Error(`tensor data out of order at ${t.name}`);
    const [be, bb] = BLOCK[t.type] ?? [0, 0];
    t.bytes = be ? elements(t) / be * bb : end - t.offset;
  });
  return { version, kv, nKv, tensors, alignment, dataStart };
}

const pad = (n: number, a: number) => Math.ceil(n / a) * a;
const elements = (t: { dims: number[] }) => t.dims.reduce((a, b) => a * b, 1);

function toF32(src: Buffer, type: number, n: number): Float32Array {
  const out = new Float32Array(n);
  if (type === T.F32) out.set(new Float32Array(src.buffer, src.byteOffset, n));
  else if (type === T.F16) out.set(new Float16Array(src.buffer.slice(src.byteOffset, src.byteOffset + 2 * n)));
  else if (type === T.BF16) { const w = new Uint32Array(out.buffer); for (let i = 0; i < n; i++) w[i] = src.readUInt16LE(2 * i) << 16; }
  else if (type === T.Q8_0) {
    const h = new Float16Array(1), hb = new Uint8Array(h.buffer);
    for (let b = 0; b < n / 32; b++) {
      hb[0] = src[34 * b]; hb[1] = src[34 * b + 1];
      for (let j = 0; j < 32; j++) out[32 * b + j] = h[0] * src.readInt8(34 * b + 2 + j);
    }
  } else throw new Error(`cannot convert from ggml type ${type}`);
  return out;
}

/** ggml's quantize_row_q4_0_ref. */
export function quantizeQ4_0(x: Float32Array): Buffer {
  const out = Buffer.alloc(x.length / 32 * 18);
  const h = new Float16Array(1), hb = new Uint8Array(h.buffer);
  for (let b = 0; b < x.length / 32; b++) {
    let amax = 0, max = 0;
    for (let j = 0; j < 32; j++) { const v = x[32 * b + j]; if (amax < Math.abs(v)) { amax = Math.abs(v); max = v; } }
    const d = Math.fround(max / -8), id = d ? Math.fround(1 / d) : 0;
    h[0] = d; out[18 * b] = hb[0]; out[18 * b + 1] = hb[1];
    for (let j = 0; j < 16; j++) {
      const lo = Math.min(15, Math.trunc(Math.fround(Math.fround(x[32 * b + j] * id) + 8.5)));
      const hi = Math.min(15, Math.trunc(Math.fround(Math.fround(x[32 * b + 16 + j] * id) + 8.5)));
      out[18 * b + 2 + j] = lo | (hi << 4);
    }
  }
  return out;
}

/** ggml's quantize_row_q8_0_ref. */
export function quantizeQ8_0(x: Float32Array): Buffer {
  const out = Buffer.alloc(x.length / 32 * 34);
  const h = new Float16Array(1), hb = new Uint8Array(h.buffer);
  for (let b = 0; b < x.length / 32; b++) {
    let amax = 0;
    for (let j = 0; j < 32; j++) amax = Math.max(amax, Math.abs(x[32 * b + j]));
    const d = Math.fround(amax / 127), id = d ? Math.fround(1 / d) : 0;
    h[0] = d; out[34 * b] = hb[0]; out[34 * b + 1] = hb[1];
    for (let j = 0; j < 32; j++) {
      const v = Math.fround(x[32 * b + j] * id);
      out.writeInt8(Math.sign(v) * Math.round(Math.abs(v)), 34 * b + 2 + j); // roundf: halves away from zero
    }
  }
  return out;
}

/** Unsigned E4M3 (FN: exponent 15 is finite up to 448), round to nearest even; returns the byte and its value. */
export function ue4m3(v: number): [number, number] {
  if (!(v > 0)) return [0, 0];
  if (v >= 448) return [0x7e, 448];
  let e = Math.floor(Math.log2(v));
  if (2 ** e > v) e--; else if (2 ** (e + 1) <= v) e++;
  if (e < -6) { // subnormal: m * 2^-9
    const m = rne(v * 512);
    return m >= 8 ? [0x08, 2 ** -6] : [m, m / 512];
  }
  let m = rne((v / 2 ** e - 1) * 8);
  if (m === 8) { m = 0; e++; }
  if (e + 7 > 15 || (e + 7 === 15 && m > 6)) return [0x7e, 448];
  return [((e + 7) << 3) | m, (1 + m / 8) * 2 ** e];
}
const rne = (x: number) => { const f = Math.floor(x), r = x - f; return r > 0.5 || (r === 0.5 && f % 2 === 1) ? f + 1 : f; };

const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
/** Index of the nearest E2M1 magnitude, ties to the smaller (as ggml's best_index_mxfp4). */
const e2m1Index = (a: number) => a <= 0.25 ? 0 : a <= 0.75 ? 1 : a <= 1.25 ? 2 : a <= 1.75 ? 3 : a <= 2.5 ? 4 : a <= 3.5 ? 5 : a <= 5 ? 6 : 7;

/** NVFP4 blocks of one expert's values, scaled by 1/global; ggml's block_nvfp4 layout (4 scale bytes, 32 nibble bytes). */
export function quantizeNvfp4(x: Float32Array, global: number): Buffer {
  const out = Buffer.alloc(x.length / 64 * 36);
  for (let b = 0; b < x.length / 64; b++) {
    for (let s = 0; s < 4; s++) {
      const base = 64 * b + 16 * s;
      let amax = 0;
      for (let j = 0; j < 16; j++) amax = Math.max(amax, Math.abs(x[base + j]));
      const [byte, d] = ue4m3(amax / 6 / global);
      out[36 * b + s] = byte;
      const inv = d ? 1 / (d * global) : 0;
      const nib = (v: number) => { const i = e2m1Index(Math.abs(v) * inv); return v < 0 && i ? i | 8 : i; };
      for (let j = 0; j < 8; j++) out[36 * b + 4 + 8 * s + j] = nib(x[base + j]) | (nib(x[base + 8 + j]) << 4);
    }
  }
  return out;
}
export const dequantE2M1 = (nibble: number) => (nibble & 8 ? -1 : 1) * E2M1[nibble & 7];

function main() {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: { to: { type: 'string', multiple: true } } });
  const [inPath, outPath] = positionals;
  if (!inPath || !outPath || !values.to?.length) throw new Error('usage: gguf-retype.ts <in.gguf> <out.gguf> --to <q4_0|q8_0|nvfp4>=<regex> [--to ...]');
  const rules = values.to.map((r) => {
    const at = r.indexOf('=');
    const target = TARGETS[r.slice(0, at) as keyof typeof TARGETS];
    if (at < 0 || target === undefined) throw new Error(`bad --to ${r}; expected q4_0=<regex>, q8_0=<regex> or nvfp4=<regex>`);
    return { target, re: new RegExp(`^(?:${r.slice(at + 1)})$`) };
  });

  const inFd = openSync(inPath, 'r');
  const h = readHeader(inFd, fstatSync(inFd).size);
  const names = new Set(h.tensors.map((t) => t.name));

  type Out = TensorInfo & { write: (fd: number) => void };
  const outs: Out[] = [];
  for (const t of h.tensors) {
    const target = rules.find((r) => r.re.test(t.name))?.target;
    const copy = () => outs.push({ ...t, write: (fd) => copyRange(inFd, h.dataStart + t.offset, t.bytes, fd) });
    if (target === undefined || target === t.type) { copy(); continue; }
    const [be, bb] = BLOCK[t.type] ?? [0, 0];
    if (!be || t.type === T.Q4_0 || t.type === T.NVFP4) throw new Error(`${t.name}: cannot convert from ggml type ${t.type}`);
    if (target === T.Q4_0 || target === T.Q8_0) {
      if (t.dims[0] % 32) throw new Error(`${t.name}: row length ${t.dims[0]} is not a multiple of 32`);
      const quantize = target === T.Q4_0 ? quantizeQ4_0 : quantizeQ8_0;
      outs.push({ ...t, type: target, bytes: elements(t) / 32 * BLOCK[target][1], write: (fd) => {
        writeSync(fd, quantize(toF32(readRange(inFd, h.dataStart + t.offset, elements(t) / be * bb), t.type, elements(t))));
      } });
    } else {
      const [ne0, ne1, nExp] = t.dims;
      const scaleName = t.name.replace(/\.weight$/, '.scale');
      if (t.dims.length !== 3 || ne0 % 64 || names.has(scaleName)) throw new Error(`${t.name}: expected an expert tensor [ne0 % 64 == 0, ne1, n_expert] without ${scaleName}`);
      const per = ne0 * ne1;
      const globals = new Float32Array(nExp);
      outs.push({ ...t, type: T.NVFP4, bytes: elements(t) / 64 * 36, write: (fd) => {
        for (let e = 0; e < nExp; e++) {
          const x = toF32(readRange(inFd, h.dataStart + t.offset + e * per / be * bb, per / be * bb), t.type, per);
          let amax = 0; for (const v of x) amax = Math.max(amax, Math.abs(v));
          globals[e] = amax ? Math.fround(amax / (6 * 448)) : 1;
          writeSync(fd, quantizeNvfp4(x, globals[e]));
        }
      } });
      outs.push({ name: scaleName, dims: [nExp], type: T.F32, offset: 0, bytes: 4 * nExp, write: (fd) => writeSync(fd, new Uint8Array(globals.buffer)) });
    }
    console.error(`${t.name}: ggml type ${t.type} -> ${target === T.NVFP4 ? 'nvfp4 + .scale' : target === T.Q4_0 ? 'q4_0' : 'q8_0'}`);
  }

  // Header: magic, version, counts, verbatim KV, tensor infos with new types and offsets; data padded per tensor.
  let offset = 0;
  const infos = outs.map((t) => {
    const name = Buffer.from(t.name);
    const b = Buffer.alloc(8 + name.length + 4 + 8 * t.dims.length + 4 + 8);
    let o = b.writeBigUInt64LE(BigInt(name.length)); o += name.copy(b, o);
    o = b.writeUInt32LE(t.dims.length, o);
    for (const d of t.dims) o = b.writeBigUInt64LE(BigInt(d), o);
    o = b.writeUInt32LE(t.type, o); b.writeBigUInt64LE(BigInt(offset), o);
    offset += pad(t.bytes, h.alignment);
    return b;
  });
  const head = Buffer.alloc(24);
  head.write('GGUF', 0, 'ascii'); head.writeUInt32LE(h.version, 4);
  head.writeBigUInt64LE(BigInt(outs.length), 8); head.writeBigUInt64LE(BigInt(h.nKv), 16);
  const header = Buffer.concat([head, h.kv, ...infos]);
  const outFd = openSync(outPath, 'w');
  writeSync(outFd, header); writeSync(outFd, Buffer.alloc(pad(header.length, h.alignment) - header.length));
  for (const t of outs) { t.write(outFd); writeSync(outFd, Buffer.alloc(pad(t.bytes, h.alignment) - t.bytes)); }
  closeSync(outFd); closeSync(inFd);
}

function readRange(fd: number, pos: number, n: number) {
  const b = Buffer.allocUnsafe(n);
  for (let got = 0; got < n;) got += readSync(fd, b, got, n - got, pos + got);
  return b;
}

function copyRange(fd: number, pos: number, n: number, outFd: number) {
  const chunk = 64 << 20;
  for (let done = 0; done < n; done += chunk) writeSync(outFd, readRange(fd, pos + done, Math.min(chunk, n - done)));
}

if (import.meta.main) main();
