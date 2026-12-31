package pl.bombifikator

import android.content.ContentResolver
import android.content.ContentValues
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore

class PhotoGallery(private val resolver: ContentResolver) {
    fun emptyPhoto(name: String): Uri? = resolver.insert(
        MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
        ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, JPEG)
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Bombifikator")
        },
    )

    fun saved(content: ByteArray, name: String): Uri? {
        val photo = emptyPhoto(name) ?: return null
        val isWritten = runCatching {
            resolver.openOutputStream(photo)?.use { it.write(content) } != null
        }.getOrDefault(false)
        if (!isWritten) remove(photo)
        return photo.takeIf { isWritten }
    }

    fun content(photo: Uri): ByteArray? = runCatching {
        resolver.openInputStream(photo)?.use { it.readBytes() }
    }.getOrNull()

    fun remove(photo: Uri) {
        runCatching { resolver.delete(photo, null, null) }
    }

    companion object {
        const val JPEG = "image/jpeg"
    }
}
