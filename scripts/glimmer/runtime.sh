# Re-evaluating the LiteLLM derivation can take longer than loading the model.
glimmer_build() {
  local link=build/glimmer-$1 file=scripts/glimmer/$2.nix
  shift 2
  if [[ -e $link && $link.ready -nt $file && $link.ready -nt scripts/glimmer/pkgs.nix ]]; then
    return
  fi
  mkdir -p build
  nix build --out-link "$link" --file "$file" "$@"
  touch "$link.ready"
}
