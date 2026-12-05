//! `Decompressor::decompress_to_slice`: frames decode into a slice of fixed
//! length as `decompress` decodes them, and nothing is written past it.
//! Content that does not fit fails at the header of a frame with a
//! Frame_Content_Size, and where it runs past the end of one without. On
//! any input, corrupt input included, the verdict is the one
//! `decompress_stream` gives on all of the input and the slice in one call.

mod common;

use common::{c_compress2, lcg_bytes, zstd_bulk, zstd_stream};
use rust_zstd::decode::{DecodeDict, DecodeOptions};
use rust_zstd::{compress, Decompressor};
use std::io::Write;
use zstd::zstd_safe::zstd_sys as sys;

use sys::ZSTD_cParameter as P;

const DST_TOO_SMALL: &str = "Destination buffer is too small";

/// What the slice and the bytes after it hold before a decode.
const CANARY: u8 = 0xC3;
const GUARD: usize = 64;

/// `d.decompress_to_slice(src, ..)` into a slice of `len` bytes, which it
/// returns, followed by `GUARD` bytes that must stay as they were. Both
/// start as `CANARY` bytes.
fn to_slice(d: &mut Decompressor, src: &[u8], len: usize) -> (Result<usize, String>, Vec<u8>) {
    let mut buf = vec![CANARY; len + GUARD];
    let r = d.decompress_to_slice(src, &mut buf[..len]);
    assert!(
        buf[len..].iter().all(|&b| b == CANARY),
        "wrote past a {len}-byte slice: {r:?}"
    );
    buf.truncate(len);
    (r, buf)
}

/// `to_slice` that must succeed with `want`.
fn assert_decodes(what: &str, d: &mut Decompressor, src: &[u8], len: usize, want: &[u8]) {
    let (r, buf) = to_slice(d, src, len);
    assert_eq!(r, Ok(want.len()), "{what}: {len}-byte slice");
    assert!(buf[..want.len()] == *want, "{what}: content differs");
}

/// The content and verdict of `decompress_stream` on all of `src` and a
/// `len`-byte `dst` in one call per frame, with `finish` after.
fn stream_once(d: &mut Decompressor, src: &[u8], len: usize) -> Result<Vec<u8>, String> {
    d.reset();
    let mut dst = vec![0u8; len];
    let (mut ip, mut op) = (0, 0);
    while d.decompress_stream(src, &mut ip, &mut dst, &mut op)? == 0 && ip < src.len() {}
    d.finish()?;
    dst.truncate(op);
    Ok(dst)
}

/// Contents whose last bytes come from each kind of copy: a long match of
/// offset 1, of a short period, of a long offset, literals, raw blocks, and
/// RLE blocks; each over more than one block.
fn shapes() -> Vec<(&'static str, Vec<u8>)> {
    let text = b"The quick brown fox jumps over the lazy dog. ".repeat(4500);
    let random = lcg_bytes(200_000, 7);
    let tail = |head: &[u8], tail: &[u8]| [head, tail].concat();
    vec![
        ("text", text.clone()),
        ("random", random.clone()),
        ("zeros", vec![0u8; 200_000]),
        ("zero_tail", tail(&random[..100_000], &[0u8; 100_000])),
        (
            "period_tail",
            tail(&random[..60_000], &b"abc".repeat(40_000)),
        ),
        ("text_tail", tail(&random[..60_000], &text[..140_000])),
        ("literal_tail", tail(&text[..150_000], &random[..3_000])),
    ]
}

/// Small contents around the wide copies' overshoot.
fn small() -> Vec<Vec<u8>> {
    let text = b"zstd frame, zstd block, zstd sequence. ".repeat(200);
    [0, 1, 2, 3, 5, 16, 31, 32, 33, 63, 64, 65, 100, 1000, 4096]
        .into_iter()
        .map(|n| text[..n].to_vec())
        .collect()
}

/// libzstd frame of blocks of at most 1 KiB, with a Frame_Content_Size if
/// `content_size`.
fn small_blocks(data: &[u8], content_size: bool) -> Vec<u8> {
    c_compress2(
        data,
        &[
            (P::ZSTD_c_compressionLevel, 3),
            (P::ZSTD_c_experimentalParam18, 1024),
            (P::ZSTD_c_contentSizeFlag, i32::from(content_size)),
        ],
    )
}

/// Frames of `data`, each named and with or without a
/// Frame_Content_Size.
fn frames(data: &[u8]) -> Vec<(&'static str, bool, Vec<u8>)> {
    vec![
        ("rust", true, compress(data, 3)),
        ("bulk", true, zstd_bulk(data, 3)),
        ("bulk19", true, zstd_bulk(data, 19)),
        ("stream", false, zstd_stream(data, 3)),
        ("small_blocks", false, small_blocks(data, false)),
    ]
}

/// The default decompressor, and serial ones on the SIMD and the portable
/// copies.
fn decompressors() -> Vec<(&'static str, Decompressor)> {
    let serial = |simd| {
        Decompressor::with_options(&DecodeOptions {
            min_parallel_blocks: usize::MAX,
            simd,
            ..DecodeOptions::default()
        })
    };
    vec![
        ("default", Decompressor::new()),
        ("serial", serial(true)),
        ("portable", serial(false)),
    ]
}

fn skippable(payload: &[u8]) -> Vec<u8> {
    let mut f = 0x184D_2A53u32.to_le_bytes().to_vec();
    f.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    f.extend_from_slice(payload);
    f
}

#[test]
fn round_trip_into_exact_and_larger_slices() {
    for (copies, mut d) in decompressors() {
        let contents = shapes()
            .into_iter()
            .chain(small().into_iter().map(|c| ("small", c)));
        for (shape, data) in contents {
            for (kind, _, frame) in frames(&data) {
                for extra in [0, 1, 31, 32, 33, 1000] {
                    let what = format!("{copies} {shape} {} {kind} +{extra}", data.len());
                    assert_decodes(&what, &mut d, &frame, data.len() + extra, &data);
                }
            }
        }
    }
}

#[test]
fn exactly_full_slice_decodes_and_one_byte_less_fails() {
    for (copies, mut d) in decompressors() {
        let contents = shapes()
            .into_iter()
            .chain(small().into_iter().map(|c| ("small", c)));
        for (shape, data) in contents {
            for (kind, _, frame) in frames(&data) {
                let what = format!("{copies} {shape} {} {kind}", data.len());
                assert_decodes(&what, &mut d, &frame, data.len(), &data);
                if !data.is_empty() {
                    let (r, _) = to_slice(&mut d, &frame, data.len() - 1);
                    assert!(
                        r.as_ref().is_err_and(|e| e.starts_with(DST_TOO_SMALL)),
                        "{what}: {r:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn several_frames_decode_one_after_another() {
    let shapes = shapes();
    let (a, b, c) = (&shapes[0].1, &shapes[3].1, &shapes[5].1);
    let input = [
        compress(a, 3),
        zstd_stream(b, 3),
        compress(&[], 3),
        small_blocks(c, true),
        zstd_stream(&a[..1000], 1),
    ]
    .concat();
    let want = [&a[..], b, c, &a[..1000]].concat();
    let mut d = Decompressor::new();
    assert_decodes("frames", &mut d, &input, want.len(), &want);
    assert_decodes("frames", &mut d, &input, want.len() + 100, &want);
    for short in [1, 999, 1000, 1001, want.len()] {
        let (r, _) = to_slice(&mut d, &input, want.len() - short);
        assert!(
            r.as_ref().is_err_and(|e| e.starts_with(DST_TOO_SMALL)),
            "{short} bytes short: {r:?}"
        );
    }
}

#[test]
fn skippable_frames_are_skipped() {
    let data = &shapes()[5].1;
    let (one, two) = (zstd_stream(data, 3), compress(&data[..5000], 3));
    let want = [&data[..], &data[..5000]].concat();
    let input = [
        skippable(b"head"),
        one,
        skippable(&[]),
        skippable(&lcg_bytes(70_000, 1)),
        two,
        skippable(b"tail"),
    ]
    .concat();
    let mut d = Decompressor::new();
    assert_decodes("skippable", &mut d, &input, want.len(), &want);
    let only = [skippable(b"a"), skippable(&[])].concat();
    assert_decodes("only skippable", &mut d, &only, 0, &[]);
    assert_decodes("nothing", &mut d, &[], 0, &[]);
    let (r, _) = to_slice(&mut d, &only[..only.len() - 1], 10);
    assert!(r.is_err(), "truncated skippable frame: {r:?}");
}

/// A frame whose Frame_Content_Size is past the slice writes nothing.
#[test]
fn content_size_past_the_slice_fails_at_the_header() {
    let mut d = Decompressor::new();
    let contents = shapes()
        .into_iter()
        .chain(small().into_iter().map(|c| ("small", c)));
    for (shape, data) in contents {
        for (kind, content_size, frame) in frames(&data) {
            if !content_size || data.is_empty() {
                continue;
            }
            for len in [data.len() - 1, data.len() / 2, 0] {
                let (r, buf) = to_slice(&mut d, &frame, len);
                let what = format!("{shape} {} {kind} into {len}", data.len());
                assert_eq!(
                    r,
                    Err(format!(
                        "{DST_TOO_SMALL}: frame content size {}, {len} bytes left",
                        data.len()
                    )),
                    "{what}"
                );
                assert!(
                    buf.iter().all(|&b| b == CANARY),
                    "{what}: wrote to the slice"
                );
            }
        }
    }
    // The second frame's size counts against what the first left.
    let input = [compress(&[7; 100], 3), compress(&[8; 100], 3)].concat();
    let (r, _) = to_slice(&mut d, &input, 199);
    assert_eq!(
        r,
        Err(format!(
            "{DST_TOO_SMALL}: frame content size 100, 99 bytes left"
        ))
    );
}

#[test]
fn content_past_the_slice_fails_without_a_content_size() {
    for (copies, mut d) in decompressors() {
        for (shape, data) in shapes() {
            for (kind, content_size, frame) in frames(&data) {
                if content_size {
                    continue;
                }
                for short in [1, 2, 31, 32, 33, 1000, 131_072, data.len()] {
                    let len = data.len() - short;
                    let (r, _) = to_slice(&mut d, &frame, len);
                    let what = format!("{copies} {shape} {kind} into {len}");
                    assert_eq!(r, Err(DST_TOO_SMALL.to_string()), "{what}");
                }
            }
        }
    }
}

/// Frames from a dictionary decode with the decompressor's: the slice's
/// last bytes copy matches that reach into the dictionary, and with no
/// dictionary such a frame fails.
#[test]
fn dictionary_frames_decode_into_a_slice() {
    let raw =
        b"{\"id\":17,\"user\":\"alpha\",\"tags\":[\"bravo\",\"delta\"],\"score\":0.5} ".repeat(64);
    let dict = DecodeDict::new(&raw).unwrap();
    let mut with_dict = zstd::bulk::Compressor::with_dictionary(3, &raw).unwrap();
    let stream_with_dict = |data: &[u8]| {
        let mut e = zstd::stream::Encoder::with_dictionary(Vec::new(), 3, &raw).unwrap();
        e.write_all(data).unwrap();
        e.finish().unwrap()
    };
    let mut d = Decompressor::with_dict(&dict);
    let mut plain = Decompressor::new();
    let mut contents: Vec<Vec<u8>> = (1..300).map(|n| raw[13..13 + n].to_vec()).collect();
    contents.push([&raw[..2000], &lcg_bytes(500, 3), &raw[100..3000]].concat());
    let mut reach = 0;
    for data in contents {
        for (kind, frame) in [
            ("bulk", with_dict.compress(&data).unwrap()),
            ("stream", stream_with_dict(&data)),
        ] {
            let what = format!("{kind} {}", data.len());
            assert_decodes(&what, &mut d, &frame, data.len(), &data);
            let (r, _) = to_slice(&mut d, &frame, data.len() - 1);
            assert!(r.is_err(), "{what}: one byte less: {r:?}");
            match to_slice(&mut plain, &frame, data.len()) {
                (Ok(n), buf) => assert!(buf[..n] == data[..], "{what}: without"),
                (Err(_), _) => reach += 1,
            }
        }
    }
    assert!(reach > 500, "{reach} frames reach into the dictionary");
    // Dictionary_ID 42, Frame_Content_Size 3, one raw block "abc".
    let needs = [
        0x28, 0xB5, 0x2F, 0xFD, 0x21, 42, 3, 0x19, 0, 0, b'a', b'b', b'c',
    ];
    let (r, _) = to_slice(&mut plain, &needs, 3);
    assert_eq!(
        r,
        Err("Frame needs dictionary 42, none is loaded".to_string())
    );
    let (r, _) = to_slice(&mut d, &needs, 3);
    assert_eq!(
        r,
        Err("Frame needs dictionary 42, dictionary 0 is loaded".to_string())
    );
}

/// The window limit holds as `decompress_stream` holds it: a frame above
/// it decodes in one pass only with a Frame_Content_Size.
#[test]
fn window_limit_is_decompress_streams_verdict() {
    let data = &shapes()[5].1;
    let windowed = |content_size: bool| {
        c_compress2(
            data,
            &[
                (P::ZSTD_c_windowLog, 17),
                (P::ZSTD_c_contentSizeFlag, i32::from(content_size)),
            ],
        )
    };
    let mut d = Decompressor::new();
    d.set_window_log_max(16);
    let (r, _) = to_slice(&mut d, &windowed(false), data.len());
    assert!(
        r.as_ref()
            .is_err_and(|e| e.contains("the streaming limit is")),
        "{r:?}"
    );
    assert_decodes("content size", &mut d, &windowed(true), data.len(), data);
    d.set_window_log_max(17);
    assert_decodes("at the limit", &mut d, &windowed(false), data.len(), data);
}

/// Truncated and corrupted frames: no write past the slice, and the
/// verdict and content of `decompress_stream` in one call.
#[test]
fn corrupt_input_fails_cleanly() {
    let data = [&lcg_bytes(3000, 5)[..], &b"corrupt frames, ".repeat(1500)].concat();
    let mut d = Decompressor::new();
    let mut s = Decompressor::new();
    let mut cases = 0;
    for (kind, _, frame) in frames(&data) {
        let mut inputs: Vec<Vec<u8>> = (0..frame.len())
            .step_by(5)
            .map(|n| frame[..n].to_vec())
            .collect();
        for at in (0..frame.len()).step_by(3) {
            for flip in [0x01, 0x80, 0xFF] {
                let mut f = frame.clone();
                f[at] ^= flip;
                inputs.push(f);
            }
        }
        for input in inputs {
            for len in [data.len(), data.len() - 7] {
                let (r, buf) = to_slice(&mut d, &input, len);
                let want = stream_once(&mut s, &input, len);
                match (&r, &want) {
                    (Ok(n), Ok(w)) => assert!(buf[..*n] == **w, "{kind}: content differs"),
                    (Err(_), Err(_)) => {}
                    _ => panic!(
                        "{kind} into {len}: {r:?}, decompress_stream {:?}",
                        want.map(|w| w.len())
                    ),
                }
                cases += 1;
            }
        }
    }
    assert!(cases > 10_000, "{cases} cases");
}

/// The blocks of a frame decoded on the rayon pool are held to the slice
/// as the serial ones are.
#[cfg(feature = "parallel")]
#[test]
fn parallel_blocks_stay_within_the_slice() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut d = Decompressor::with_options(&DecodeOptions {
        min_parallel_blocks: 1,
        min_parallel_bytes: 0,
        ..DecodeOptions::default()
    });
    pool.install(|| {
        for (shape, data) in shapes() {
            for content_size in [true, false] {
                let frame = small_blocks(&data, content_size);
                let what = format!("{shape} content size {content_size}");
                assert_decodes(&what, &mut d, &frame, data.len(), &data);
                for short in [1, 33, 1024, 50_000] {
                    let (r, _) = to_slice(&mut d, &frame, data.len() - short);
                    assert!(
                        r.as_ref().is_err_and(|e| e.starts_with(DST_TOO_SMALL)),
                        "{what}, {short} short: {r:?}"
                    );
                }
            }
        }
    });
}
