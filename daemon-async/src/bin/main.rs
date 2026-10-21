#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use daemon_common::{protocol, uart};
use embassy_executor::Spawner;
use embassy_time::Timer;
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
    let (rx, tx) = daemon_async::init_uart(
        peripherals.UART1,
        peripherals.GPIO16,
        peripherals.GPIO17,
        daemon_async::READ_BUF_SIZE as u16,
        daemon_async::AT_CMD,
    );

    daemon_common::uart::listen(&spawner, tx, rx);
    spawner.spawn(test_ack().unwrap());
    spawner.spawn(dispatcher().unwrap());
}

#[embassy_executor::task]
async fn test_ack() {
    info!("running ack test");
    let msg = daemon_common::protocol::Message::Ack;

    Timer::after_secs(1).await;
    daemon_common::uart::send(msg).await;
    info!("queued ACK");
}

#[embassy_executor::task]
async fn dispatcher() {
    loop {
        match uart::recv().await {
            protocol::Message::Input(input) => {
                info!(
                    "RECV: Input id={} model={:?} payload={:?}",
                    input.id, input.model, input.payload
                );

                // let result = run_model(&input.model, &input.payload);
                let result = 1.0 as f64;

                uart::send(protocol::Message::Output(daemon_common::protocol::Output {
                    id: input.id,
                    model: input.model,
                    payload: [result],
                }))
                .await;
            }
            protocol::Message::Output(_) => unreachable!(),
            protocol::Message::Ack => unreachable!(), // never arrives, the lib consumes it
        }
    }
}
