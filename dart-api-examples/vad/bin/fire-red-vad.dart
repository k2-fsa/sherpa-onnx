// Remove silence with fire-red-vad. From vad, run ./run-fire-red-vad.sh.
// See ../README.md for model downloads and usage.
import 'vad.dart' as vad;

void main(List<String> arguments) => vad.main(arguments);
