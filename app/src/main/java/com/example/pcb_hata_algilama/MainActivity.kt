package com.example.pcb_hata_algilama

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    private lateinit var tflite: Interpreter
    private val labels = listOf("open", "short", "mousebite", "spur", "copper", "pin-hole")
    private lateinit var overlayView: OverlayView
    private val CAMERA_PERMISSION_CODE = 101

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        overlayView = OverlayView(this)
        addContentView(overlayView, ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT
        ))

        checkCameraPermission()

        try {
            tflite = Interpreter(loadModelFile())
            Toast.makeText(this, "Model Başarıyla Yüklendi!", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Log.e("PCB_DEBUG", "Model Yükleme Hatası: ${e.message}")
        }
        startCamera()
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = assets.openFd("best_float32.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, fileDescriptor.startOffset, fileDescriptor.declaredLength)
    }

    private fun checkCameraPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = androidx.camera.lifecycle.ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val viewFinder = findViewById<androidx.camera.view.PreviewView>(R.id.viewFinder)

            val viewPort = androidx.camera.core.ViewPort.Builder(
                android.util.Rational(1, 1),
                viewFinder.display.rotation
            ).build()

            val preview = androidx.camera.core.Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalysis = setupImageAnalysis()

            val useCaseGroup = androidx.camera.core.UseCaseGroup.Builder()
                .addUseCase(preview)
                .addUseCase(imageAnalysis)
                .setViewPort(viewPort)
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, androidx.camera.core.CameraSelector.DEFAULT_BACK_CAMERA, useCaseGroup)
            } catch (e: Exception) {
                Log.e("PCB_DEBUG", "Kamera Hatası: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun setupImageAnalysis(): androidx.camera.core.ImageAnalysis {
        val imageAnalysis = androidx.camera.core.ImageAnalysis.Builder()
            .setBackpressureStrategy(androidx.camera.core.ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(androidx.camera.core.ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalysis.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy ->
            // processImage fonksiyonuna imageProxy'yi gönderiyoruz, o içerde parçalayacak
            processImage(imageProxy)
        }
        return imageAnalysis
    }

    private fun processImage(imageProxy: androidx.camera.core.ImageProxy) {
        try {
            var bitmap = imageProxyToBitmap(imageProxy)
            if (bitmap != null) {
                // 1. ADIM: Kareye Kırp (DeepPCB formatı için merkeze odaklan)
                bitmap = centerCrop(bitmap)

                // 2. ADIM: Siyah-Beyaz Yap (Opsiyonel ama DeepPCB modeli için önerilir)
                bitmap = toGrayscale(bitmap)

                val imageProcessor = ImageProcessor.Builder()
                    .add(ResizeOp(640, 640, ResizeOp.ResizeMethod.BILINEAR))
                    .add(NormalizeOp(0f, 255f))
                    .build()

                var tensorImage = TensorImage(org.tensorflow.lite.DataType.FLOAT32)
                tensorImage.load(bitmap)
                tensorImage = imageProcessor.process(tensorImage)

                // YOLOv8 output shape: [1, 10, 8400] (6 sınıf + 4 koordinat)
                val output = Array(1) { Array(10) { FloatArray(8400) } }
                tflite.run(tensorImage.buffer, output)

                val detections = mutableListOf<DetectionResult>()

                for (i in 0 until 8400) {
                    val xVal = output[0][0][i]
                    val yVal = output[0][1][i]
                    val wVal = output[0][2][i]
                    val hVal = output[0][3][i]

                    var maxScore = 0f
                    var classIndex = -1
                    for (c in 0 until 6) {
                        val score = output[0][c + 4][i]
                        if (score > maxScore) {
                            maxScore = score
                            classIndex = c
                        }
                    }

                    // Güven eşiğini biraz artırabilirsin (örn: 0.30f)
                    if (maxScore > 0.05f && classIndex != -1) {
                        val factorX = overlayView.width.toFloat() / 640f
                        val factorY = overlayView.height.toFloat() / 640f

                        val left = (xVal - (wVal / 2f)) * factorX
                        val top = (yVal - (hVal / 2f)) * factorY
                        val right = (xVal + (wVal / 2f)) * factorX
                        val bottom = (yVal + (hVal / 2f)) * factorY

                        detections.add(DetectionResult(RectF(left, top, right, bottom), labels[classIndex], maxScore))
                    }
                }
                runOnUiThread { overlayView.setResults(detections) }
            }
        } finally {
            imageProxy.close()
        }
    }

    // YARDIMCI FONKSİYONLAR
    private fun imageProxyToBitmap(imageProxy: androidx.camera.core.ImageProxy): Bitmap? {
        val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
        val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun centerCrop(srcBmp: Bitmap): Bitmap {
        val size = if (srcBmp.width >= srcBmp.height) srcBmp.height else srcBmp.width
        return Bitmap.createBitmap(srcBmp, (srcBmp.width / 2) - (size / 2), (srcBmp.height / 2) - (size / 2), size, size)
    }

    private fun toGrayscale(srcBmp: Bitmap): Bitmap {
        val dstBmp = Bitmap.createBitmap(srcBmp.width, srcBmp.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(dstBmp)
        val paint = Paint()
        val colorMatrix = ColorMatrix().apply { setSaturation(0f) }
        paint.colorFilter = ColorMatrixColorFilter(colorMatrix)
        canvas.drawBitmap(srcBmp, 0f, 0f, paint)
        return dstBmp
    }
}

class OverlayView(context: Context) : View(context) {
    private var results: List<DetectionResult> = emptyList()
    private val paint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 8f
    }
    private val textPaint = Paint().apply {
        color = Color.YELLOW
        textSize = 50f
        style = Paint.Style.FILL
    }

    fun setResults(newResults: List<DetectionResult>) {
        results = newResults
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        results.forEach { result ->
            canvas.drawRect(result.boundingBox, paint)
            canvas.drawText("${result.label} %${(result.score * 100).toInt()}", result.boundingBox.left, result.boundingBox.top - 10f, textPaint)
        }
    }
}

data class DetectionResult(val boundingBox: RectF, val label: String, val score: Float)