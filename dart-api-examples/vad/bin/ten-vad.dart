// Remove silence with ten-vad. From vad, run ./run-ten-vad.sh.
// See ../README.md for model downloads and usage.
import 'vad.dart' as vad;

void main(List<String> arguments) => vad.main(arguments);
