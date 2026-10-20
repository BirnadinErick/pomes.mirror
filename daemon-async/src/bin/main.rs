#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use daemon_async::create_signal;
use embassy_executor::Spawner;
use log::info;

daemon_async::firmware_boilerplate!();

#[allow(
    clippy::large_stack_frames,
    reason = "it's not unusual to allocate larger buffers etc. in main"
)]
#[esp_rtos::main]
async fn main(spawner: Spawner) {
    // generator version: 1.3.0
    // generator parameters: --chip esp32s2 -o esp32s2-solo-2 -o unstable-hal -o embassy -o log -o zed -o esp
    let peripherals = daemon_async::init_hal();
    daemon_async::bootstrap_pins(&peripherals);

    daemon_async::init_rtos(peripherals.TIMG0, peripherals.SW_INTERRUPT);
    info!("Embassy initialized!");

    // UART Driver
    let (rx, _tx) = daemon_async::init_uart(
        peripherals.UART0,
        peripherals.GPIO44,
        peripherals.GPIO43,
        daemon_async::READ_BUF_SIZE as u16,
        daemon_async::AT_CMD,
    );
    let signal = create_signal();

    spawner.spawn(daemon_async::reader(rx, &signal).unwrap());
}
