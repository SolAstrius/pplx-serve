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
      # opencv-python (via mlx-vlm, for the OCR env) ships its arm64 wheel tagged macOS 15, above nixpkgs'
      # minimum macOS, so the wheel is skipped for a from-source build of OpenCV. Take the wheel.
      opencvOverlay = final: prev: {
        opencv-python = prev.opencv-python.overrideAttrs (old: {
          src = pkgs.fetchurl {
            url = "https://files.pythonhosted.org/packages/54/9e/cf62919a706d3288f1a5d9158d5614f1c44e0c3ee978cc769f942a22a232/opencv_python-5.1.0.95-cp37-abi3-macosx_15_0_arm64.whl";
            hash = "sha256-C2L7PHEIbqljaeD0fjsRlJNFsvMBuI3/l8ksURgXbXs=";
          };
          nativeBuildInputs = [ final.pyprojectWheelHook ];
        });
      };
      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope (
        nixpkgs.lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          mlxOverlay
          opencvOverlay
        ]
      );
      env = pythonSet.mkVirtualEnv "pplx-serve-env" workspace.deps.default;
      # With the `ocr` extra: mlx-vlm (PaddleOCR-VL, PP-DocLayoutV3) and kraken (PyTorch) for the OCR worker.
      envOcr = pythonSet.mkVirtualEnv "pplx-serve-ocr-env" (workspace.deps.default // { pplx-serve = [ "ocr" ]; });

      # The CLLG polytonic Greek recognition model for kraken (Inria, CC-BY-4.0), version 26.11.
      krakenCllg = pkgs.fetchurl {
        name = "cllg-polytonic-26.11.safetensors";
        url = "https://zenodo.org/api/records/23999544/files/CLLG%20-%203.safetensors/content";
        hash = "sha256-uEU2XVqibFI1n1o/aPgNTWnCweTjT4eAqGHW+sb4UU0=";
      };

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

      pplx-serve-ocr =
        pkgs.runCommand "pplx-serve-ocr-${pythonSet.pplx-serve.version}"
          {
            meta = pplx-serve.meta // {
              description = "pplx-serve with the OCR recognizers (PaddleOCR-VL, Kraken) for its index worker";
            };
          }
          ''
            mkdir -p $out/bin
            ln -s ${envOcr}/bin/pplx-serve $out/bin/pplx-serve
          '';
    in
    {
      packages.${system} = {
        default = pplx-serve;
        inherit pplx-serve pplx-serve-ocr env krakenCllg;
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
