package pl.bombifikator

import android.content.Intent
import android.net.Uri
import android.util.Base64
import android.webkit.JavascriptInterface
import java.util.concurrent.atomic.AtomicReference

class PhotoBridge(private val gallery: PhotoGallery, private val open: (Intent) -> Unit) {
    private val sharedPhoto = AtomicReference<Uri?>(null)

    fun offer(photo: Uri) {
        sharedPhoto.set(photo)
    }

    @JavascriptInterface
    fun takeSharedPhoto(): String {
        val content = sharedPhoto.getAndSet(null)?.let(gallery::content) ?: return ""
        return "data:image/*;base64," + Base64.encodeToString(content, Base64.NO_WRAP)
    }

    @JavascriptInterface
    fun savePhoto(content: String, name: String): Boolean = gallery.saved(decoded(content), name) != null

    @JavascriptInterface
    fun sharePhoto(content: String, name: String) {
        val photo = gallery.saved(decoded(content), name) ?: return
        val message = Intent(Intent.ACTION_SEND)
            .setType(PhotoGallery.JPEG)
            .putExtra(Intent.EXTRA_STREAM, photo)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        open(Intent.createChooser(message, null))
    }

    private fun decoded(content: String): ByteArray = Base64.decode(content, Base64.DEFAULT)
}
