use serde::{Deserialize, Serialize};

const INPUT_MSG_PAYLOAD_MAX_SIZE: usize = 29;
const OUTPUT_MSG_PAYLOAD_MAX_SIZE: usize = 1;

#[derive(Debug, Serialize, Deserialize, PartialEq, PartialOrd)]
pub enum Model {
    LDAUnoptimized,
    LDAOptimized,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, PartialOrd)]
pub struct Input {
    pub id: usize,
    pub model: Model,
    pub payload: [f64; INPUT_MSG_PAYLOAD_MAX_SIZE],
}

#[derive(Debug, Serialize, Deserialize, PartialEq, PartialOrd)]
pub struct Output {
    pub id: usize,
    pub model: Model,
    pub payload: [f64; OUTPUT_MSG_PAYLOAD_MAX_SIZE],
}

#[derive(Debug, Serialize, Deserialize, PartialEq, PartialOrd)]
pub enum Message {
    Ack,
    Input(Input),
    Output(Output),
}

// TODO: cfg the project so v can run tests on the protocol on the host
// #[cfg(test)]
// mod tests {
//     use super::*;
//     use postcard::{from_bytes, from_bytes_cobs, to_slice, to_slice_cobs};

//     #[test]
//     fn ack_round_trip() {
//         let mut buf = [0u8; 16];
//         let bytes = to_slice(&Message::Ack, &mut buf).unwrap();
//         let decoded: Message = from_bytes(bytes).unwrap();
//         assert_eq!(decoded, Message::Ack);
//     }

//     #[test]
//     fn ack_wire_format() {
//         // Pins the wire format: Ack is variant 0, encoded as one byte.
//         let mut buf = [0u8; 16];
//         let bytes = to_slice(&Message::Ack, &mut buf).unwrap();
//         assert_eq!(bytes, &[0x00]);
//     }

//     #[test]
//     fn ack_cobs_round_trip() {
//         let mut buf = [0u8; 16];
//         let encoded = to_slice_cobs(&Message::Ack, &mut buf).unwrap();

//         // COBS frame always ends with the 0x00 delimiter
//         assert_eq!(*encoded.last().unwrap(), 0x00);

//         let mut frame = [0u8; 16];
//         frame[..encoded.len()].copy_from_slice(encoded);
//         let decoded: Message = from_bytes_cobs(&mut
// frame[..encoded.len()]).unwrap();         assert_eq!(decoded, Message::Ack);
//     }

//     #[test]
//     fn unknown_variant_is_rejected() {
//         // Variant index 1 doesn't exist yet
//         let result: Result<Message, _> = from_bytes(&[0x01]);
//         assert!(result.is_err());
//     }
// }
