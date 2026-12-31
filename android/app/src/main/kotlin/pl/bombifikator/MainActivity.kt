package pl.bombifikator

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.view.WindowInsets
import android.webkit.CookieManager
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.TextView
import android.window.OnBackInvokedDispatcher

class MainActivity : Activity() {
    private val site: Uri = Uri.parse(BuildConfig.SITE_URL)
    private lateinit var page: WebView
    private lateinit var offline: TextView
    private lateinit var gallery: PhotoGallery
    private lateinit var bridge: PhotoBridge
    private var chosenPhoto: ValueCallback<Array<Uri>>? = null
    private var cameraPhoto: Uri? = null

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        gallery = PhotoGallery(contentResolver)
        bridge = PhotoBridge(gallery) { intent -> runOnUiThread { startActivity(intent) } }
        page = WebView(this).apply {
            setBackgroundColor(getColor(android.R.color.transparent))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            webViewClient = SiteClient()
            webChromeClient = PhotoChooser()
            addJavascriptInterface(bridge, "BombifikatorAndroid")
        }
        offline = TextView(this).apply {
            setText(R.string.offline)
            textSize = 18f
            textAlignment = View.TEXT_ALIGNMENT_CENTER
            gravity = android.view.Gravity.CENTER
            visibility = View.GONE
            setOnClickListener { openSite() }
        }
        setContentView(FrameLayout(this).apply {
            addView(page)
            addView(offline)
            setOnApplyWindowInsetsListener { view, insets ->
                keepClearOfSystemBars(view, insets)
                insets
            }
        })
        listenToBackGestures()
        rememberSharedPhoto(intent)
        openSite()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (rememberSharedPhoto(intent)) {
            page.evaluateJavascript("window.dispatchEvent(new Event('shared-photo'))", null)
        }
    }

    override fun onPause() {
        super.onPause()
        CookieManager.getInstance().flush()
    }

    @SuppressLint("GestureBackNavigation")
    @Deprecated("Deprecated in Java")
    override fun onBackPressed() = goBack()

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        val taken = cameraPhoto
        val isAccepted = resultCode == RESULT_OK
        val photo = if (requestCode == CAMERA_REQUEST) taken else data?.data
        if (!isAccepted && taken != null) gallery.remove(taken)
        cameraPhoto = null
        chosenPhoto?.onReceiveValue(if (isAccepted && photo != null) arrayOf(photo) else null)
        chosenPhoto = null
    }

    private fun listenToBackGestures() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        onBackInvokedDispatcher.registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, ::goBack)
    }

    private fun goBack() {
        if (page.canGoBack()) page.goBack() else finish()
    }

    private fun openSite() {
        offline.visibility = View.GONE
        page.visibility = View.VISIBLE
        page.loadUrl(BuildConfig.SITE_URL)
    }

    private fun rememberSharedPhoto(intent: Intent): Boolean {
        if (intent.action != Intent.ACTION_SEND) return false
        @Suppress("DEPRECATION")
        val photo = intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)?.takeIf { it.scheme == "content" } ?: return false
        bridge.offer(photo)
        return true
    }

    private fun keepClearOfSystemBars(view: View, insets: WindowInsets) {
        @Suppress("DEPRECATION")
        view.setPadding(
            insets.systemWindowInsetLeft,
            insets.systemWindowInsetTop,
            insets.systemWindowInsetRight,
            insets.systemWindowInsetBottom,
        )
    }

    private inner class SiteClient : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            if (request.url.host == site.host) return false
            startActivity(Intent(Intent.ACTION_VIEW, request.url))
            return true
        }

        override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
            if (!request.isForMainFrame) return
            page.visibility = View.GONE
            offline.visibility = View.VISIBLE
        }
    }

    private inner class PhotoChooser : WebChromeClient() {
        override fun onShowFileChooser(
            view: WebView,
            callback: ValueCallback<Array<Uri>>,
            parameters: FileChooserParams,
        ): Boolean {
            chosenPhoto?.onReceiveValue(null)
            chosenPhoto = callback
            val isOpened = runCatching {
                if (parameters.isCaptureEnabled) openCamera() else openGallery()
            }.isSuccess
            if (!isOpened) chosenPhoto = null
            return isOpened
        }
    }

    @Suppress("DEPRECATION")
    private fun openCamera() {
        val photo = checkNotNull(gallery.emptyPhoto("bombifikator-${System.currentTimeMillis()}.jpg"))
        cameraPhoto = photo
        startActivityForResult(
            Intent(MediaStore.ACTION_IMAGE_CAPTURE)
                .putExtra(MediaStore.EXTRA_OUTPUT, photo)
                .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION),
            CAMERA_REQUEST,
        )
    }

    @Suppress("DEPRECATION")
    private fun openGallery() {
        startActivityForResult(
            Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE),
            GALLERY_REQUEST,
        )
    }

    private companion object {
        const val CAMERA_REQUEST = 1
        const val GALLERY_REQUEST = 2
    }
}
