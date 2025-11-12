from whisper_service.transcribe import transcribe as transcribe_function
from whisper_service import load_model as load_model_function


class TranscribeResult:
    def __init__(self, is_success: bool = False, text: str = ""):
        self.is_success = is_success
        self.text = text


def recognize(
    audio: str, model_name: str, partial_result_received=None, output_data_received=None
):
    """Returns True if the recognition process finishes successfully."""
    try:
        loaded_model = load_model_function(
            model_name, output_data_receive=output_data_received
        )
        result = transcribe_function(
            model=loaded_model,
            audio=audio,
            verbose=True,
            partial_result_receive=partial_result_received,
            output_data_receive=output_data_received,
        )
        return TranscribeResult(True, result["text"])
    except Exception as e:
        if output_data_received:
            output_data_received(str(e))
        return TranscribeResult()


def recognize_batch(audio_files: list, model_name: str, output_data_received=None):
    """Recognizes multiple audio files in batch mode."""
    results = []
    try:
        loaded_model = load_model_function(
            model_name, output_data_receive=output_data_received
        )
        for audio in audio_files:
            try:
                result = transcribe_function(
                    model=loaded_model,
                    audio=audio,
                    verbose=True,
                    output_data_receive=output_data_received,
                )
                results.append(TranscribeResult(True, result["text"]))
            except Exception as e:
                if output_data_received:
                    output_data_received(f"Error processing {audio}: {str(e)}")
                results.append(TranscribeResult(False, ""))

        return results
    except Exception as e:
        if output_data_received:
            output_data_received(str(e))
        return []
