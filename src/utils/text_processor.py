"""
Text Post-Processing Utilities
Provides functions to improve transcription output quality.
"""
import re
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class TextProcessingOptions:
    """Options for text post-processing."""
    merge_segments: bool = True  # Merge short segments into sentences
    add_punctuation: bool = True  # Ensure proper punctuation
    remove_filler_words: bool = False  # Remove "um", "uh", etc.
    normalize_whitespace: bool = True  # Clean up extra spaces
    smart_capitalize: bool = True  # Capitalize sentence starts


# Common filler words in different languages
FILLER_WORDS = {
    'zh': ['那个', '这个', '然后', '就是', '嗯', '啊', '呃'],
    'en': ['um', 'uh', 'like', 'you know', 'basically', 'actually', 'literally'],
    'ja': ['えーと', 'あの', 'まあ', 'その'],
}

# Chinese punctuation that ends a sentence
ZH_SENTENCE_ENDINGS = {'。', '！', '？', '；', '…'}
# English punctuation that ends a sentence
EN_SENTENCE_ENDINGS = {'.', '!', '?', ';'}


def merge_segments_to_sentences(
    segments: List[dict],
    language: str = 'auto',
    min_sentence_length: int = 10,
    max_sentence_length: int = 200
) -> str:
    """
    Merge transcription segments into coherent sentences.

    Args:
        segments: List of segment dicts with 'text' key
        language: Language code ('zh', 'en', 'auto')
        min_sentence_length: Minimum characters before allowing sentence break
        max_sentence_length: Maximum characters before forcing break

    Returns:
        Merged text as coherent paragraphs
    """
    if not segments:
        return ""

    # Extract text from segments
    texts = []
    for seg in segments:
        if isinstance(seg, dict):
            text = seg.get('text', '')
        elif hasattr(seg, 'text'):
            text = seg.text
        else:
            text = str(seg)
        texts.append(text.strip())

    # Detect language if auto
    if language == 'auto':
        sample = ' '.join(texts[:5])
        language = detect_language(sample)

    # Merge based on language
    if language == 'zh':
        return _merge_chinese_segments(texts, min_sentence_length, max_sentence_length)
    else:
        return _merge_english_segments(texts, min_sentence_length, max_sentence_length)


def _merge_chinese_segments(
    texts: List[str],
    min_length: int,
    max_length: int
) -> str:
    """Merge Chinese text segments into sentences."""
    result = []
    current_sentence = ""

    for text in texts:
        if not text:
            continue

        # Check if current text ends with sentence-ending punctuation
        ends_sentence = text and text[-1] in ZH_SENTENCE_ENDINGS

        if current_sentence:
            # Check if we should merge or start new
            if len(current_sentence) < min_length:
                # Keep merging
                current_sentence += text
            elif len(current_sentence) + len(text) > max_length:
                # Too long, break here
                if not current_sentence[-1] in ZH_SENTENCE_ENDINGS:
                    current_sentence += '。'
                result.append(current_sentence)
                current_sentence = text
            else:
                current_sentence += text
        else:
            current_sentence = text

        if ends_sentence and len(current_sentence) >= min_length:
            result.append(current_sentence)
            current_sentence = ""

    # Add remaining text
    if current_sentence:
        if current_sentence and current_sentence[-1] not in ZH_SENTENCE_ENDINGS:
            current_sentence += '。'
        result.append(current_sentence)

    return '\n\n'.join(result)


def _merge_english_segments(
    texts: List[str],
    min_length: int,
    max_length: int
) -> str:
    """Merge English text segments into sentences."""
    result = []
    current_sentence = ""

    for text in texts:
        if not text:
            continue

        # Check if current text ends with sentence-ending punctuation
        ends_sentence = text and text.rstrip()[-1] in EN_SENTENCE_ENDINGS if text.rstrip() else False

        if current_sentence:
            # Add space between segments
            if not current_sentence.endswith(' '):
                current_sentence += ' '

            if len(current_sentence) < min_length:
                current_sentence += text
            elif len(current_sentence) + len(text) > max_length:
                if current_sentence.rstrip() and current_sentence.rstrip()[-1] not in EN_SENTENCE_ENDINGS:
                    current_sentence = current_sentence.rstrip() + '.'
                result.append(current_sentence.strip())
                current_sentence = text
            else:
                current_sentence += text
        else:
            current_sentence = text

        if ends_sentence and len(current_sentence) >= min_length:
            result.append(current_sentence.strip())
            current_sentence = ""

    if current_sentence:
        if current_sentence.rstrip() and current_sentence.rstrip()[-1] not in EN_SENTENCE_ENDINGS:
            current_sentence = current_sentence.rstrip() + '.'
        result.append(current_sentence.strip())

    return '\n\n'.join(result)


def detect_language(text: str) -> str:
    """
    Simple language detection based on character analysis.

    Returns:
        'zh' for Chinese, 'en' for English/other
    """
    if not text:
        return 'en'

    chinese_chars = 0
    total_chars = 0

    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            chinese_chars += 1
        if char.isalpha() or '\u4e00' <= char <= '\u9fff':
            total_chars += 1

    if total_chars == 0:
        return 'en'

    return 'zh' if chinese_chars / total_chars > 0.3 else 'en'


def remove_filler_words(text: str, language: str = 'auto') -> str:
    """Remove filler words from text."""
    if language == 'auto':
        language = detect_language(text)

    fillers = FILLER_WORDS.get(language, FILLER_WORDS['en'])

    for filler in fillers:
        # Remove filler words (case insensitive for English)
        if language == 'en':
            pattern = r'\b' + re.escape(filler) + r'\b'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        else:
            text = text.replace(filler, '')

    # Clean up extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_punctuation(text: str, language: str = 'auto') -> str:
    """Normalize punctuation in text."""
    if language == 'auto':
        language = detect_language(text)

    if language == 'zh':
        # Convert English punctuation to Chinese
        replacements = {
            ',': '，',
            '.': '。',
            '?': '？',
            '!': '！',
            ':': '：',
            ';': '；',
            '(': '（',
            ')': '）',
        }
    else:
        # Ensure consistent English punctuation
        replacements = {
            '，': ',',
            '。': '.',
            '？': '?',
            '！': '!',
        }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def smart_capitalize(text: str) -> str:
    """Capitalize first letter of sentences."""
    if not text:
        return text

    # Capitalize after sentence endings
    result = []
    capitalize_next = True

    for char in text:
        if capitalize_next and char.isalpha():
            result.append(char.upper())
            capitalize_next = False
        else:
            result.append(char)
            if char in '.!?':
                capitalize_next = True

    return ''.join(result)


def process_transcription(
    segments: List,
    options: Optional[TextProcessingOptions] = None,
    language: str = 'auto'
) -> str:
    """
    Apply all text processing to transcription segments.

    Args:
        segments: List of transcription segments
        options: Processing options
        language: Language code

    Returns:
        Processed text as coherent paragraphs
    """
    if options is None:
        options = TextProcessingOptions()

    # Merge segments
    if options.merge_segments:
        text = merge_segments_to_sentences(segments, language)
    else:
        # Just join with spaces
        texts = []
        for seg in segments:
            if isinstance(seg, dict):
                texts.append(seg.get('text', ''))
            elif hasattr(seg, 'text'):
                texts.append(seg.text)
            else:
                texts.append(str(seg))
        text = ' '.join(texts)

    # Detect language for remaining processing
    if language == 'auto':
        language = detect_language(text)

    # Remove filler words
    if options.remove_filler_words:
        text = remove_filler_words(text, language)

    # Normalize whitespace
    if options.normalize_whitespace:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = text.strip()

    # Normalize punctuation
    if options.add_punctuation:
        text = normalize_punctuation(text, language)

    # Smart capitalize (for English)
    if options.smart_capitalize and language != 'zh':
        text = smart_capitalize(text)

    return text


def segments_to_continuous_text(segments: List, language: str = 'auto') -> str:
    """
    Quick function to convert segments to continuous readable text.
    Uses default options for best readability.

    Args:
        segments: List of transcription segments
        language: Language code

    Returns:
        Continuous readable text
    """
    options = TextProcessingOptions(
        merge_segments=True,
        add_punctuation=True,
        remove_filler_words=False,
        normalize_whitespace=True,
        smart_capitalize=True
    )
    return process_transcription(segments, options, language)

