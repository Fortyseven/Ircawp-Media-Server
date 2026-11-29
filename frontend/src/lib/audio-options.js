// Text-to-speech options. The server (POST /audio/speech) is authoritative;
// these mirror its limits so the form can refuse what a request would reject.

export const MAX_SPEECH_CHARS = 4096;
export const MIN_SPEED = 0.25;
export const MAX_SPEED = 4;
export const DEFAULT_SPEED = 1;

// `pcm` is left out: raw samples cannot be played or saved as a usable file.
export const SPEECH_FORMATS = [
    { value: "mp3", label: "mp3" },
    { value: "wav", label: "wav · lossless" },
    { value: "flac", label: "flac · lossless" },
    { value: "opus", label: "opus" },
    { value: "aac", label: "aac" },
];
export const DEFAULT_SPEECH_FORMAT = "mp3";

// Voice choices are one string: a built-in voice name, or "bin:<id>" for a
// clip in the media bin that is cloned at generation time.
const BIN_PREFIX = "bin:";

export function binVoice(binId) {
    return `${BIN_PREFIX}${binId}`;
}

export function parseVoiceChoice(choice) {
    if (typeof choice === "string" && choice.startsWith(BIN_PREFIX)) {
        return { binId: choice.slice(BIN_PREFIX.length) };
    }
    return { name: choice || "" };
}

export function isValidSpeed(speed) {
    const value = Number(speed);
    return (
        speed !== "" &&
        speed !== null &&
        value >= MIN_SPEED &&
        value <= MAX_SPEED
    );
}

export function speechExtension(format) {
    return format || DEFAULT_SPEECH_FORMAT;
}

// Dark tile with a signal-yellow waveform, for audio history entries.
export const AUDIO_PLACEHOLDER =
    "data:image/svg+xml;utf8," +
    encodeURIComponent(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 120">' +
            '<rect width="160" height="120" fill="#0d0d0d"/>' +
            '<g fill="#ffbb00">' +
            [24, 44, 30, 62, 78, 50, 66, 36, 54, 28, 40, 22]
                .map(
                    (h, i) =>
                        `<rect x="${20 + i * 10.5}" y="${60 - h / 2}" width="5" height="${h}" rx="2.5"/>`,
                )
                .join("") +
            "</g></svg>",
    );
