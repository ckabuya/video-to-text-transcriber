use std::env;
use std::io::{self, Read, Write};
use std::path::PathBuf;

use tinyasr::{Models, Transcription, Word};

fn quoted(text: &str) -> String {
    let mut result = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            ch if ch.is_control() => result.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => result.push(ch),
        }
    }
    result.push('"');
    result
}

fn write_words(output: &mut impl Write, words: &[Word]) -> io::Result<()> {
    write!(output, "[")?;
    for (index, word) in words.iter().enumerate() {
        if !word.start.is_finite() || !word.end.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid word timestamp"));
        }
        if index > 0 {
            write!(output, ",")?;
        }
        write!(
            output,
            "{{\"text\":{},\"start\":{:.3},\"end\":{:.3},\"join\":{}}}",
            quoted(&word.text), word.start, word.end, word.join
        )?;
    }
    writeln!(output, "]")?;
    output.flush()
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() == 2 && args[1] == "--version" {
        println!("{}", tinyasr::version());
        return Ok(());
    }
    if args.len() != 4 {
        return Err("Usage: tinyasr-runner MODEL VAD LANGUAGE".into());
    }
    let model_path = PathBuf::from(&args[1]);
    let vad_path = PathBuf::from(&args[2]);
    let language = args[3].to_str().ok_or("Language must be UTF-8")?;
    let mut models = Models::load_file(model_path, vad_path)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    models.set_threads(threads);
    let mut transcription = Transcription::new(&models, language, tinyasr::DEFAULT_BEAM)?;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut buffer = [0u8; 16384];
    let mut remaining = Vec::new();

    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        remaining.extend_from_slice(&buffer[..count]);
        let complete = remaining.len() / 4 * 4;
        let samples: Vec<f32> = remaining[..complete]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        remaining.drain(..complete);
        transcription.push(&samples);
        for words in transcription.by_ref() {
            write_words(&mut output, &words)?;
        }
    }
    if !remaining.is_empty() {
        return Err("Incomplete PCM sample".into());
    }
    transcription.finish();
    for words in transcription {
        write_words(&mut output, &words)?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("TinyASR: {error}");
        std::process::exit(1);
    }
}
