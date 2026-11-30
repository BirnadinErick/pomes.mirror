host        := "e111pc"
remote_dir  := "pomes/firmware"
target      := "xtensa-esp32s2-none-elf"
artifacts   := "artifacts"
remote_env  := ". $HOME/.cargo/env && . $HOME/export-esp.sh"

dut         := "daemon-async"
feeder      := "daemon-feeder"

# List available recipes
default:
    @just --list# Build a package on the remote machine

[private]
build pkg *features:
    ssh {{host}} '{{remote_env}} && cd {{remote_dir}} && cargo build --release --package {{pkg}} {{ if features == "" { "" } else { " --no-default-features --features " + replace(features, " ", ",") } }}'

# Copy a built binary from the remote machine
[private]
pull pkg:
    mkdir -p {{artifacts}}
    scp {{host}}:{{remote_dir}}/target/{{target}}/release/{{pkg}} {{artifacts}}/

# Build remotely, fetch, and flash a package
flash pkg *features: (build pkg features) (pull pkg)
    espflash flash --monitor {{artifacts}}/{{pkg}}

# Build, fetch, and flash the DUT firmware
infer *features: (flash dut features)

# Build, fetch, and flash the feeder firmware
feed *features: (flash feeder features)

# Build both packages remotely
build-all *features: (build dut features) (build feeder features)
