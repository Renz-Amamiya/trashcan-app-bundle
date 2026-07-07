import 'dart:io';
import 'package:flutter/cupertino.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';
import '../../../domain/models/scan_status.dart';
import 'providers/scan_provider.dart';
import 'widgets/result_overlay.dart';
import 'widgets/status_pill.dart';
import '../../../shared/theme/app_colors.dart';
import '../../../shared/widgets/glass_card.dart';

class CameraScreen extends ConsumerStatefulWidget {
  const CameraScreen({super.key});

  @override
  ConsumerState<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends ConsumerState<CameraScreen>
    with WidgetsBindingObserver {
  final _yoloController = YOLOViewController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive) {
      _yoloController.stop();
      ref.read(scanProvider.notifier).stopScanning();
    } else if (state == AppLifecycleState.resumed) {
      _yoloController.restartCamera();
      ref.read(scanProvider.notifier).startScanning();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final scanState = ref.watch(scanProvider);

    return CupertinoPageScaffold(
      backgroundColor: CupertinoColors.black,
      child: Stack(
        children: [
          Positioned.fill(
            child: YOLOView(
              modelPath: Platform.isIOS
                  ? 'assets/models/best_yolo26m_eksperimen4.mlpackage.zip'
                  : 'assets/models/best_yolo26m_eksperimen4.tflite',
              controller: _yoloController,
              confidenceThreshold: 0.2,
              iouThreshold: 0.5,

              lensFacing: LensFacing.back,
              onResult: (List<YOLOResult> results) {
                ref.read(scanProvider.notifier).onResult(results);
              },
              onPerformanceMetrics: (YOLOPerformanceMetrics metrics) {
                ref.read(scanProvider.notifier).onPerformanceMetrics(metrics);
              },
            ),
          ),

          Positioned.fill(
            child: DecoratedBox(
              decoration: const BoxDecoration(
                gradient: RadialGradient(
                  center: Alignment(0.0, 1.2),
                  radius: 1.2,
                  colors: [
                    Color.fromARGB(102, 123, 44, 191),
                    CupertinoColors.transparent,
                  ],
                ),
              ),
            ),
          ),

          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      StatusPill(status: scanState.status),
                      if (scanState.fps > 0)
                        GlassCard(
                          blur: 12,
                          color: AppColors.glassMedium,
                          borderRadius: 100,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 10,
                            vertical: 7,
                          ),
                          child: Text(
                            '${scanState.fps.toStringAsFixed(0)} FPS  ${scanState.inferenceMs.toStringAsFixed(0)}ms',
                            style: const TextStyle(
                              color: CupertinoColors.white,
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 0.5,
                            ),
                          ),
                        ),
                      GestureDetector(
                        onTap: () {
                          final notifier = ref.read(scanProvider.notifier);
                          if (scanState.status == ScanStatus.paused) {
                            _yoloController.restartCamera();
                            notifier.startScanning();
                          } else {
                            _yoloController.stop();
                            notifier.stopScanning();
                          }
                        },
                        child: GlassCard(
                          blur: 12,
                          color: AppColors.glassMedium,
                          borderRadius: 100,
                          padding: const EdgeInsets.all(10),
                          child: Icon(
                            scanState.status == ScanStatus.paused
                                ? CupertinoIcons.play_arrow_solid
                                : CupertinoIcons.pause_fill,
                            color: CupertinoColors.white,
                            size: 24,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const Spacer(),
                  ResultOverlay(result: scanState.result),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
