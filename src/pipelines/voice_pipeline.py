from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np 
import io
import librosa
import streamlit as st
from src.utils.logger import setup_logger

logger = setup_logger("voice_pipeline")


@st.cache_resource
def load_voice_encoder():
    """Load and cache the Resemblyzer VoiceEncoder; avoids reloading on every Streamlit rerun."""
    try:
        logger.info("Loading Resemblyzer VoiceEncoder model...")
        encoder = VoiceEncoder()
        logger.info("Resemblyzer VoiceEncoder model loaded successfully.")
        return encoder
    except Exception as e:
        logger.error(f"Failed to load VoiceEncoder: {e}", exc_info=True)
        raise e


def get_voice_embedding(audio_bytes):
    """Convert raw audio bytes into a 256-d speaker embedding vector."""
    try:
        logger.info("Computing voice embedding from audio bytes...")
        encoder = load_voice_encoder()

        # Resample to 16kHz — required by Resemblyzer for consistent embeddings
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)

        # Normalize and trim silence before embedding
        wav = preprocess_wav(audio)
        embedding = encoder.embed_utterance(wav)

        logger.info("Successfully generated voice embedding.")
        return embedding.tolist()
    except Exception as e:
        logger.error(f"Voice embedding extraction error: {e}", exc_info=True)
        st.error('Voice recog error')
        return None


def identify_speaker(new_embedding, candidates_dict, threshold=0.65):
    """
    Match a voice embedding against stored candidate embeddings using cosine similarity.
    Returns the best-matching student ID and score, or (None, score) if below threshold.
    """
    try:
        if new_embedding is None or not candidates_dict:
            logger.warning("Empty voice embedding or candidates dict provided to identify_speaker.")
            return None, 0.0

        logger.info(f"Identifying speaker against {len(candidates_dict)} candidate(s) (threshold={threshold})...")
        best_sid = None
        best_score = -1.0

        for sid, stored_embedding in candidates_dict.items():
            if stored_embedding:
                # Dot product of two unit vectors equals cosine similarity
                similarity = np.dot(new_embedding, stored_embedding)
                if similarity > best_score:
                    best_score = similarity
                    best_sid = sid

        if best_score >= threshold:
            logger.info(f"Speaker identified successfully: Student ID {best_sid} (Score: {best_score:.4f})")
            return best_sid, best_score

        logger.info(f"No matching speaker found. Best match was Student ID {best_sid} with Score {best_score:.4f} (below threshold {threshold})")
        return None, best_score
    except Exception as e:
        logger.error(f"Error identifying speaker: {e}", exc_info=True)
        return None, 0.0


def process_bulk_audio(audio_bytes, candidates_dict, threshold=0.65):
    """
    Split a long audio recording by silence, embed each speech segment,
    and return a dict of {student_id: best_similarity_score} for matched speakers.
    """
    try:
        logger.info(f"Processing bulk audio file for {len(candidates_dict)} candidate(s)...")
        encoder = load_voice_encoder()

        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)

        # Split on silence; top_db=30 means segments quieter than 30dB below peak are treated as silence
        segments = librosa.effects.split(audio, top_db=30)

        identified_results = {}
        logger.info(f"Detected {len(segments)} audio segment(s) based on silence splitting.")

        for i, (start, end) in enumerate(segments):
            # Skip segments shorter than 0.5 seconds — too brief for reliable identification
            if (end - start) < sr * 0.5:
                continue

            segment_audio = audio[start:end]
            wav = preprocess_wav(segment_audio)
            embedding = encoder.embed_utterance(wav)

            sid, score = identify_speaker(embedding, candidates_dict, threshold)

            if sid:
                # Keep only the highest-confidence match per student across all segments
                if sid not in identified_results or score > identified_results[sid]:
                    identified_results[sid] = score
                    logger.info(f"Segment #{i+1}: Matched Student ID {sid} with high confidence (Score: {score:.4f})")

        logger.info(f"Bulk audio processing finished. Identified {len(identified_results)} unique student(s).")
        return identified_results
    except Exception as e:
        logger.error(f"Bulk voice process error: {e}", exc_info=True)
        st.error('Bulk process error')
        return {}