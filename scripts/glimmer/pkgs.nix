let
  nixpkgs = builtins.fetchTree {
    type = "github";
    owner = "NixOS";
    repo = "nixpkgs";
    rev = "ac588ef1c914865dad517b337ea0eb9694a4021c";
    narHash = "sha256-XuAV2cUwaod3Bt4XFVqiXz3v1w2ex16W6Sv4S7EWres=";
  };
in
import nixpkgs { system = "aarch64-darwin"; }
