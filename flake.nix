{
  description = "pplx-embed-v2 embeddings and late-interaction rerank on Apple silicon (MLX)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
    }:
    let
      # MLX runs on Apple silicon only.
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python312;

      # The Python environment comes from uv.lock, wheels preferred.
      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

      # mlx's extension finds libmlx.dylib at @loader_path/lib, which the separate mlx-metal wheel
      # provides. In one venv they share site-packages; in the store each wheel has its own path,
      # so point the extension at mlx-metal's copy and re-sign it.
      mlxOverlay = final: prev: {
        mlx = prev.mlx.overrideAttrs (old: {
          nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.darwin.sigtool ];
          postFixup = (old.postFixup or "") + ''
            for so in $out/${python.sitePackages}/mlx/*.so; do
              install_name_tool -add_rpath ${final.mlx-metal}/${python.sitePackages}/mlx/lib "$so"
              codesign -f -s - "$so"
            done
          '';
        });
      };
      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope (
        nixpkgs.lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          mlxOverlay
        ]
      );
      env = pythonSet.mkVirtualEnv "pplx-serve-env" workspace.deps.default;

      pplx-serve =
        pkgs.runCommand "pplx-serve-${pythonSet.pplx-serve.version}"
          {
            meta = {
              description = "pplx-embed-v2 embeddings and late-interaction rerank on Apple silicon (MLX)";
              license = pkgs.lib.licenses.asl20;
              platforms = [ system ];
              mainProgram = "pplx-serve";
            };
          }
          ''
            mkdir -p $out/bin
            ln -s ${env}/bin/pplx-serve $out/bin/pplx-serve
          '';
    in
    {
      packages.${system} = {
        default = pplx-serve;
        inherit pplx-serve env;
      };

      apps.${system}.default = {
        type = "app";
        program = "${pplx-serve}/bin/pplx-serve";
        meta.description = "Run pplx-serve";
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          python
          pkgs.uv
        ];
        env = {
          UV_PYTHON = python.interpreter;
          UV_PYTHON_DOWNLOADS = "never";
        };
        shellHook = "unset PYTHONPATH";
      };

      darwinModules.default = import ./nix/darwin-module.nix self;

      formatter.${system} = pkgs.nixfmt-rfc-style;
    };
}
