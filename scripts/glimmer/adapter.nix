let
  pkgs = import ./pkgs.nix;
  python = pkgs.python313Packages;
  litellm = python.litellm;
in
python.toPythonApplication (litellm.overridePythonAttrs (old: {
  dependencies = old.dependencies ++ litellm.optional-dependencies.proxy;
  postPatch = old.postPatch + ''
    substituteInPlace litellm/responses/litellm_completion_transformation/transformation.py \
      --replace-fail 'url=item.get("image_url") or "", detail=item.get("detail") or "auto"' 'url=item.get("image_url") or ""'
  '';
  env.LITELLM_LOCAL_MODEL_COST_MAP = "True";
}))
