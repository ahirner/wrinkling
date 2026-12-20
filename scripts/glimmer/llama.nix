let
  source = builtins.fetchTree {
    type = "github";
    owner = "ggml-org";
    repo = "llama.cpp";
    rev = "53e4a1aa6f88a40e9046d23f43b28e9d6c32b8ee";
    narHash = "sha256-7OVRpXGzFbH+mDYYjsbx4U4FqK1T3kKHomiZaEvGADQ=";
  };
  pkgs = import ./pkgs.nix;
  scope = pkgs.callPackage (source + "/.devops/nix/scope.nix") { llamaVersion = "0.0.13504"; };
in
(scope.llama-cpp.override { useWebUi = false; }).overrideAttrs (old: {
  webui = null;
  cmakeFlags = old.cmakeFlags ++ [
    (pkgs.lib.cmakeFeature "LLAMA_BUILD_NUMBER" "13504")
    (pkgs.lib.cmakeFeature "LLAMA_BUILD_COMMIT" source.shortRev)
    (pkgs.lib.cmakeBool "LLAMA_BUILD_TESTS" false)
  ];
})
