# nix-darwin module: pplx-serve as a launchd user agent.
#
#   services.pplx-serve = {
#     enable = true;
#     indexer.url = "https://index.example.org";   # optional: also lease indexing work
#   };
flake:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.pplx-serve;
  inherit (lib) mkOption types;
  optionalEnv = name: value: lib.optionalAttrs (value != null) { ${name} = toString value; };
in
{
  options.services.pplx-serve = {
    enable = lib.mkEnableOption "pplx-serve, pplx-embed-v2 embeddings and rerank on the GPU";

    package = mkOption {
      type = types.package;
      default = flake.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "pplx-serve.packages.\${system}.default";
      description = "The pplx-serve package.";
    };

    host = mkOption {
      type = types.either types.str (types.listOf types.str);
      default = "127.0.0.1";
      example = [ "10.0.1.19" "10.0.2.23" ];
      description = ''
        Address, or list of addresses, to listen on: each one that is up (several VPNs, whichever is
        connected). One that comes up later restarts the service. Anything but loopback is reachable by
        others: set apiKey for /v1.
      '';
    };

    port = mkOption {
      type = types.port;
      default = 8711;
      description = "Port to listen on.";
    };

    contextDir = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Local pplx-embed-v2-context-0.6b weights; null downloads the pinned revision from Hugging Face.";
    };

    lateDir = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Local MLX pplx-embed-v2-late-0.6b weights; null downloads the pinned revision from Hugging Face.";
    };

    adaptersDir = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Directory of LoRA adapters of the context model; null: `adapters` beside the context weights.";
    };

    apiKey = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Bearer key required on /v1/* when set. It lands in the world-readable store and the agent's plist.";
    };

    indexer = {
      url = mkOption {
        type = types.nullOr types.str;
        default = null;
        example = "https://index.example.org";
        description = "An indexer's /work API: with it set the server also embeds windows it leases from there.";
      };
      tokenFile = mkOption {
        type = types.nullOr types.str;
        default = null;
        description = "File holding the indexer's bearer token; null: ~/.config/pplx-serve/indexer-token.";
      };
      workerName = mkOption {
        type = types.nullOr types.str;
        default = null;
        description = "Name the worker reports; null: the host's short name.";
      };
      onBattery = mkOption {
        type = types.bool;
        default = false;
        description = "Default for working on battery; the policy file (POST /worker) overrides it.";
      };
    };

    environment = mkOption {
      type = types.attrsOf types.str;
      default = { };
      example = {
        PPLX_WORKER_MAX_WINDOWS = "64";
      };
      description = "Further PPLX_* settings (see the README).";
    };

    logFile = mkOption {
      type = types.nullOr types.str;
      default = null;
      example = "/Users/me/Library/Logs/pplx-serve.log";
      description = "Where stdout and stderr go; null discards them.";
    };
  };

  config = lib.mkIf cfg.enable {
    launchd.user.agents.pplx-serve.serviceConfig = {
      Label = "ink.astrius.pplx-serve";
      ProgramArguments = [ (lib.getExe cfg.package) ];
      EnvironmentVariables = {
        PPLX_HOST = lib.concatStringsSep "," (lib.toList cfg.host);
        PPLX_PORT = toString cfg.port;
      }
      // optionalEnv "PPLX_CONTEXT_DIR" cfg.contextDir
      // optionalEnv "PPLX_LATE_DIR" cfg.lateDir
      // optionalEnv "PPLX_ADAPTERS_DIR" cfg.adaptersDir
      // optionalEnv "PPLX_API_KEY" cfg.apiKey
      // optionalEnv "PPLX_INDEXER_URL" cfg.indexer.url
      // optionalEnv "PPLX_INDEXER_TOKEN_FILE" cfg.indexer.tokenFile
      // optionalEnv "PPLX_WORKER_NAME" cfg.indexer.workerName
      // lib.optionalAttrs cfg.indexer.onBattery { PPLX_WORKER_ON_BATTERY = "1"; }
      // cfg.environment;
      KeepAlive = true;
      RunAtLoad = true;
      # With none of the addresses up the process exits, and on a new one it restarts; launchd retries.
      ThrottleInterval = 30;
    }
    // lib.optionalAttrs (cfg.logFile != null) {
      StandardOutPath = cfg.logFile;
      StandardErrorPath = cfg.logFile;
    };
  };
}
