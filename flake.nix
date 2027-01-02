{
  description = "Local AI benchmark for AMD Radeon and Ryzen AI systems on Linux";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      each = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      manifest = (nixpkgs.lib.importTOML ./Cargo.toml).package;
    in {
      packages = each (pkgs: rec {
        amd-ai-bench = pkgs.rustPlatform.buildRustPackage {
          pname = manifest.name;
          version = manifest.version;
          # Only what the binary is built from, so edits elsewhere do not rebuild it.
          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./src
              ./data/fonts
              ./data/quality/v1.json
              ./registry/models.json
              ./registry/engines.json
              ./registry/runtimes.json
              # Submissions as published, which the tests check still validate.
              ./tests/submissions
            ];
          };
          cargoLock.lockFile = ./Cargo.lock;
          # Some tests write under the home folder, which the build sandbox does not have.
          preCheck = "export HOME=$(mktemp -d)";
          meta = {
            description = manifest.description;
            homepage = manifest.homepage;
            license = pkgs.lib.licenses.mit;
            mainProgram = "aab";
            platforms = pkgs.lib.platforms.unix;
          };
        };
        default = amd-ai-bench;
      });

      apps = each (pkgs: rec {
        amd-ai-bench = {
          type = "app";
          program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.default}/bin/aab";
        };
        default = amd-ai-bench;
      });

      overlays.default = final: prev: {
        amd-ai-bench = self.packages.${final.stdenv.hostPlatform.system}.default;
      };
    };
}
