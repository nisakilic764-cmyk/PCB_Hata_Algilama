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
            val preview = androidx.camera.core.Preview.Builder().build().also {
                it.setSurfaceProvider(findViewById<androidx.camera.view.PreviewView>(R.id.viewFinder).surfaceProvider)
            }
            try {
                cameraProvider.unbindAll()
                val imageAnalysis = setupImageAnalysis()
                cameraProvider.bindToLifecycle(this, androidx.camera.core.CameraSelector.DEFAULT_BACK_CAMERA, preview, imageAnalysis)
            } catch (e: Exception) {
                Log.e("PCB_DEBUG", "Kamera Hatası: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun setupImageAnalysis(): androidx.camera.core.ImageAnalysis {
        val imageAnalysis = androidx.camera.core.ImageAnalysis.Builder()
            .setBackpressureStrategy(androidx.camera.core.ImageAnalysis.STRATEGY_BLOCK_PRODUCER)
            .setOutputImageFormat(androidx.camera.core.ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalysis.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy ->
            Log.d("PCB_DEBUG", "Analizör: Kare yakalandı!")
            processImage(imageProxy)
        }
        return imageAnalysis
    }

    private fun processImage(imageProxy: androidx.camera.core.ImageProxy) {
        try {
            val bitmap = imageProxyToBitmap(imageProxy)
            if (bitmap != null) {
                val imageProcessor = ImageProcessor.Builder()
                    .add(ResizeOp(640, 640, ResizeOp.ResizeMethod.BILINEAR))
                    .add(NormalizeOp(0f, 255f))
                    .build()

                var tensorImage = TensorImage(org.tensorflow.lite.DataType.FLOAT32)
                tensorImage.load(bitmap)
                tensorImage = imageProcessor.process(tensorImage)

                val output = Array(1) { Array(10) { FloatArray(8400) } }
                tflite.run(tensorImage.buffer, output)

                val detections = mutableListOf<DetectionResult>()
                val resultData = output[0]

                for (i in 0 until 8400) {
                    // Verileri diziden güvenli bir şekilde çekiyoruz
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

                    if (maxScore > 0.15f && classIndex != -1) {
                        val factorX = overlayView.width.toFloat() / 640f
                        val factorY = overlayView.height.toFloat() / 640f

                        // Hesaplamaları Float değerlerle yapıyoruz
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

    private fun imageProxyToBitmap(imageProxy: androidx.camera.core.ImageProxy): Bitmap? {
        val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
        val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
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