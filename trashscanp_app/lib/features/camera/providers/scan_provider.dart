import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';
import '../../../domain/models/scan_result.dart';
import '../../../domain/models/scan_status.dart';
import '../../../domain/models/waste_category.dart';

class ScanState {
  final ScanResult result;
  final ScanStatus status;
  final double inferenceMs;
  final double fps;

  const ScanState({
    required this.result,
    required this.status,
    this.inferenceMs = 0,
    this.fps = 0,
  });

  ScanState copyWith({
    ScanResult? result,
    ScanStatus? status,
    double? inferenceMs,
    double? fps,
  }) {
    return ScanState(
      result: result ?? this.result,
      status: status ?? this.status,
      inferenceMs: inferenceMs ?? this.inferenceMs,
      fps: fps ?? this.fps,
    );
  }
}

final scanProvider = NotifierProvider<ScanNotifier, ScanState>(
  ScanNotifier.new,
);

class ScanNotifier extends Notifier<ScanState> {
  int _missCount = 0;
  static const _missThreshold = 5;
  static const _metalMissThreshold = 10;
  static const _metalMinConfidence = 0.2;
  static const _defaultMinConfidence = 0.3;
  WasteCategory? _lastCategory;

  @override
  ScanState build() {
    ref.onDispose(_reset);
    return ScanState(result: ScanResult.empty(), status: ScanStatus.scanning);
  }

  void _reset() {
    _missCount = 0;
    _lastCategory = null;
  }

  int get _currentMissThreshold =>
      _lastCategory == WasteCategory.metal ? _metalMissThreshold : _missThreshold;

  void onResult(List<YOLOResult> results) {
    if (state.status == ScanStatus.paused) return;

    final best = ScanResult.best(results);

    if (best != null) {
      final minConfidence =
          best.category == WasteCategory.metal ? _metalMinConfidence : _defaultMinConfidence;

      if (best.confidence >= minConfidence) {
        _missCount = 0;
        _lastCategory = best.category;
        state = state.copyWith(result: best, status: ScanStatus.scanning);
        return;
      }
    }

    _missCount++;
    if (_missCount >= _currentMissThreshold) {
      _lastCategory = null;
      state = state.copyWith(result: ScanResult.empty(), status: ScanStatus.scanning);
    }
  }

  void onPerformanceMetrics(YOLOPerformanceMetrics metrics) {
    state = state.copyWith(
      inferenceMs: metrics.processingTimeMs,
      fps: metrics.fps,
    );
  }

  void startScanning() {
    state = state.copyWith(status: ScanStatus.scanning);
  }

  void stopScanning() {
    state = state.copyWith(status: ScanStatus.paused);
  }
}
