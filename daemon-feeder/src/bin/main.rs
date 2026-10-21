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

daemon_feeder::firmware_boilerplate!();

#[allow(
    clippy::large_stack_frames,
    reason = "it's not unusual to allocate larger buffers etc. in main"
)]
#[esp_rtos::main]
async fn main(spawner: Spawner) {
    // generator version: 1.3.0
    // generator parameters: --chip esp32s2 -o esp32s2-solo-2 -o unstable-hal -o embassy -o log -o zed -o esp
    let peripherals = daemon_feeder::init_hal();
    daemon_feeder::bootstrap_pins(&peripherals);

    daemon_feeder::init_rtos(peripherals.TIMG0, peripherals.SW_INTERRUPT);
    info!("Embassy initialized!");

    // UART Driver
    let (rx, tx) = daemon_feeder::init_uart(
        peripherals.UART1,
        peripherals.GPIO16,
        peripherals.GPIO17,
        daemon_feeder::READ_BUF_SIZE as u16,
        daemon_feeder::AT_CMD,
    );

    daemon_common::uart::listen(&spawner, tx, rx);
    // spawner.spawn(test_ack().unwrap());
    spawner.spawn(test_input().unwrap());
    spawner.spawn(dispatcher().unwrap());
}

#[embassy_executor::task]
async fn test_ack() {
    info!("running ack test (feeder)");

    Timer::after_secs(3).await;
    uart::wait_ack().await;
    info!("ACK RECVD!");
}

#[embassy_executor::task]
async fn test_input() {
    info!("Feeder waiting for ACK from DUT");

    Timer::after_secs(1).await;
    uart::wait_ack().await;
    info!("ACK RECVD!");

    info!("testing sending input");

    let mut payload = [0.0f64; 29];
    for (idx, val) in payload.iter_mut().enumerate() {
        *val = idx as f64 * 0.27;
    }
    let msg = daemon_common::protocol::Input {
        id: 1 as usize,
        model: daemon_common::protocol::Model::LDAOptimized,
        payload: payload,
    };

    daemon_common::uart::send(protocol::Message::Input(msg)).await;
    info!("Payload send");
}

#[embassy_executor::task]
async fn dispatcher() {
    loop {
        match uart::recv().await {
            protocol::Message::Input(_) => unreachable!(),
            protocol::Message::Output(out) => {
                info!(
                    "RECV: Output id={} model={:?} value={}",
                    out.id, out.model, out.payload[0]
                );
            }
            protocol::Message::Ack => unreachable!(), // never arrives, the lib consumes it
        }
    }
}
