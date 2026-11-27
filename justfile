host        := "e111pc"
remote_dir  := "pomes/firmware"
target      := "xtensa-esp32s2-none-elf"
artifacts   := "artifacts"
remote_env  := ". $HOME/.cargo/env && . $HOME/export-esp.sh"

dut         := "daemon-async"
feeder      := "daemon-feeder"

# List available recipes
default:
    @just --list

# Build a package on the remote machine
[private]
build pkg:
    ssh {{host}} '{{remote_env}} && cd {{remote_dir}} && cargo build --release --package {{pkg}}'

# Copy a built binary from the remote machine
[private]
pull pkg:
    mkdir -p {{artifacts}}
    scp {{host}}:{{remote_dir}}/target/{{target}}/release/{{pkg}} {{artifacts}}/

# Build remotely, fetch, and flash a package
flash pkg: (build pkg) (pull pkg)
    espflash flash --monitor {{artifacts}}/{{pkg}}

# Build, fetch, and flash the DUT firmware
infer: (flash dut)

# Build, fetch, and flash the feeder firmware
feed: (flash feeder)

# Build both packages remotely
build-all: (build dut) (build feeder)

# Fetch both binaries without rebuilding
pullbins: (pull dut) (pull feeder)

# Preview plots in analyzer
preview-plots:
    cd analyzer
    latexmk -pdf -interaction=nonstopmode preview.tex
    cd ..

# Shorthand syntax
pplots: (preview-plots)
