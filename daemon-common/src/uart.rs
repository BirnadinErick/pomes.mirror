use embassy_sync::{
    blocking_mutex::raw::{CriticalSectionRawMutex, NoopRawMutex},
    channel::Channel,
    signal::Signal,
};
use embedded_io_async::Write;
use esp_hal::{
    Async,
    uart::{UartRx, UartTx},
};
use log::{debug, error, info};

use crate::protocol::Message;

pub const READ_BUF_SIZE: usize = 64;
pub const AT_CMD: u8 = 0x04;
const TX_BUF_SIZE: usize = 300;

pub static TX_QUEUE: Channel<CriticalSectionRawMutex, Message, 4> =
    Channel::new();
pub static RX_QUEUE: Channel<CriticalSectionRawMutex, Message, 4> =
    Channel::new();

#[embassy_executor::task]
pub async fn writer(
    mut tx: UartTx<'static, Async>,
    _signal: &'static Signal<NoopRawMutex, usize>,
) {
    let mut tx_buf = [0u8; TX_BUF_SIZE];

    loop {
        let msg = TX_QUEUE.receive().await;

        let frames = match postcard::to_slice_cobs(&msg, &mut tx_buf) {
            Ok(fs) => fs,
            Err(_) => panic!("Failed to decode to frames!"),
        };

        if tx.write_all(frames).await.is_err() {
            panic!("Failed to write to FIFO!");
        }

        if tx.flush_async().await.is_err() {
            panic!("Failed to flush to FIFO!");
        }
    }
}

#[embassy_executor::task]
pub async fn reader(
    mut rx: UartRx<'static, Async>,
    signal: &'static Signal<NoopRawMutex, usize>,
) {
    debug!("Spawned Reader");
    const MAX_BUFFER_SIZE: usize = 10 * READ_BUF_SIZE + 16;

    let mut rbuf: [u8; MAX_BUFFER_SIZE] = [0u8; MAX_BUFFER_SIZE];
    let mut offset = 0;
    loop {
        let r =
            embedded_io_async::Read::read(&mut rx, &mut rbuf[offset..]).await;
        match r {
            Ok(len) => {
                offset += len;
                info!("Read: {len}, data: {:?}", &rbuf[..offset]);
                offset = 0;
                signal.signal(len);
            }
            Err(e) => error!("RX Error: {:?}", e),
        }
    }
}
