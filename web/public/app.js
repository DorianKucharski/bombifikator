const LONGEST_SIDE = 2048;
const JPEG_QUALITY = 0.92;
const POD_REFRESH_MS = 3000;
const PHOTO_REFRESH_MS = 2500;
const FINISHED = new Set(["done", "failed"]);
const FAILURES = {
  no_people: "Nie widzę tu człowieka, którego da się podmienić. Spróbuj innego zdjęcia.",
  unreadable: "Nie udało się odczytać tego zdjęcia.",
  internal: "Coś poszło nie tak po stronie modelu. Spróbuj jeszcze raz.",
};
const android = window.BombifikatorAndroid;
const element = (id) => document.getElementById(id);
const state = { screen: null, photo: null, version: 0, pod: null, podSkew: 0 };

class LockedError extends Error {}

async function ask(path, init) {
  const answer = await fetch(path, init);
  if (answer.status === 401) {
    showScreen("locked");
    throw new LockedError();
  }
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return answer;
}

async function askJson(path, init) {
  return (await ask(path, init)).json();
}

function toast(message) {
  const box = element("toast");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, 4000);
}

function guarded(action) {
  return async (...details) => {
    try {
      await action(...details);
    } catch (failure) {
      if (failure instanceof LockedError) return;
      console.error(failure);
      toast(navigator.onLine ? "Nie udało się. Spróbuj jeszcze raz." : "Brak internetu.");
    }
  };
}

function showScreen(name) {
  state.screen = name;
  for (const id of ["home", "photo", "locked"]) element(id).hidden = id !== name;
}

function minutesAndSeconds(seconds) {
  const whole = Math.max(0, Math.round(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function podText(pod) {
  switch (pod.phase) {
    case "asleep": return "Śpi, dotknij: obudź";
    case "waiting_for_gpu": return "Startuje";
    case "loading": return `Ładuje model ${pod.step}/${pod.steps}`;
    case "working": return "Pracuje";
    case "ready": {
      if (!pod.sleeps_at) return "Gotowy";
      return `Gotowy, sen za ${minutesAndSeconds(pod.sleeps_at - Date.now() / 1000 - state.podSkew)}`;
    }
    default: return "Brak połączenia";
  }
}

function drawPod() {
  const pod = state.pod ?? { phase: "offline" };
  const button = element("pod");
  button.dataset.phase = pod.phase;
  button.disabled = pod.phase !== "asleep";
  button.querySelector("span").textContent = podText(pod);
  element("hint").textContent = pod.phase === "asleep"
    ? "Model śpi, więc pierwsze zdjęcie potrwa około dwóch minut dłużej."
    : "";
  drawProgress();
}

async function refreshPod() {
  try {
    const pod = await askJson("/api/pod");
    state.podSkew = pod.now - Date.now() / 1000;
    state.pod = pod;
  } catch (failure) {
    if (failure instanceof LockedError) return;
    state.pod = null;
  }
  drawPod();
}

async function wakePod() {
  await ask("/api/pod/wake", { method: "POST" });
  state.pod = { phase: "waiting_for_gpu" };
  drawPod();
}

function progressOf(photo, pod) {
  const isPodStarting = ["asleep", "waiting_for_gpu", "loading"].includes(pod?.phase);
  if (photo.status === "queued" && isPodStarting) {
    const share = pod.phase === "loading" ? 5 + (20 * pod.step) / pod.steps : 3;
    return ["Budzę model", pod.phase === "loading" ? `Ładuję część ${pod.step} z ${pod.steps}.` : "Czekam na wolną kartę graficzną.", share];
  }
  if (photo.status === "queued") return ["W kolejce", "Zaraz się za nie biorę.", 25];
  if (photo.status === "describing") return ["Oglądam zdjęcie", "Szukam ludzi i dobieram postacie.", 32];
  return ["Maluję", `Osoba ${photo.person} z ${photo.people}. Każda zajmuje około pół minuty.`, 40 + (58 * (photo.person - 0.5)) / Math.max(1, photo.people)];
}

function drawProgress() {
  const photo = state.photo;
  if (state.screen !== "photo" || !photo) return;
  const isRunning = !FINISHED.has(photo.status);
  const hasFailed = photo.status === "failed";
  element("progress").hidden = !isRunning && !hasFailed;
  const [title, text, share] = hasFailed ? ["Nie wyszło", FAILURES[photo.failure] ?? FAILURES.internal, 0] : progressOf(photo, state.pod);
  element("progress-title").textContent = title;
  element("progress-text").textContent = text;
  element("progress-bar").style.width = `${share}%`;
  element("progress-bar").parentElement.hidden = hasFailed;
  element("again").disabled = isRunning;
  element("remove").disabled = isRunning;
  element("actions").hidden = isRunning && photo.versions === 0;
  element("again").textContent = photo.versions > 0 ? "Zrób inną wersję" : "Spróbuj jeszcze raz";
}

function drawComparison() {
  const { photo, version } = state;
  const original = `/api/photos/${photo.photo_id}/original`;
  const hasVersion = version > 0;
  element("before").src = original;
  element("before").hidden = !hasVersion;
  element("after").src = hasVersion ? `/api/photos/${photo.photo_id}/versions/${version}` : original;
  element("compare").dataset.single = String(!hasVersion);
  element("caption").hidden = !hasVersion;
  element("save").disabled = !hasVersion;
  element("share").disabled = !hasVersion;
  setCut(0);
  element("versions").replaceChildren(...(photo.versions > 1 ? Array.from({ length: photo.versions }, (_, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `Wersja ${index + 1}`;
    button.setAttribute("aria-pressed", String(index + 1 === version));
    button.onclick = () => { state.version = index + 1; drawComparison(); };
    return button;
  }) : []));
}

function setCut(percent) {
  element("slider").value = percent;
  element("compare").style.setProperty("--cut", `${percent}%`);
}

function openPhoto(photo) {
  state.photo = photo;
  state.version = photo.versions;
  showScreen("photo");
  drawComparison();
  drawProgress();
  if (location.hash !== `#${photo.photo_id}`) history.pushState(null, "", `#${photo.photo_id}`);
  window.scrollTo(0, 0);
}

async function refreshPhoto() {
  const shown = state.photo;
  if (state.screen !== "photo" || !shown || FINISHED.has(shown.status)) return;
  const photo = await askJson(`/api/photos/${shown.photo_id}`);
  if (state.photo?.photo_id !== photo.photo_id) return;
  state.photo = photo;
  if (photo.versions !== shown.versions) {
    state.version = photo.versions;
    drawComparison();
  }
  drawProgress();
}

function tile(photo) {
  const button = document.createElement("button");
  button.className = "tile";
  button.type = "button";
  const image = document.createElement("img");
  image.loading = "lazy";
  image.alt = "Zdjęcie";
  image.src = photo.versions > 0 ? `/api/photos/${photo.photo_id}/versions/${photo.versions}` : `/api/photos/${photo.photo_id}/original`;
  button.append(image);
  const isRunning = !FINISHED.has(photo.status);
  if (isRunning || photo.status === "failed") {
    const label = document.createElement("span");
    label.textContent = isRunning ? "W toku" : "Nie wyszło";
    button.append(label);
  }
  button.onclick = () => openPhoto(photo);
  return button;
}

async function showHome() {
  const photos = await askJson("/api/photos");
  state.photo = null;
  showScreen("home");
  element("grid").replaceChildren(...photos.map(tile));
  element("empty").hidden = photos.length > 0;
  element("get-app").hidden = Boolean(android) || !/Android/.test(navigator.userAgent);
  return photos;
}

async function shrunk(file) {
  const picture = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, LONGEST_SIDE / Math.max(picture.width, picture.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(picture.width * scale);
  canvas.height = Math.round(picture.height * scale);
  canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("empty photo"))), "image/jpeg", JPEG_QUALITY);
  });
}

async function send(file) {
  if (!file) return;
  toast("Wysyłam zdjęcie");
  const body = await shrunk(file);
  const photo = await askJson("/api/photos", { method: "POST", body, headers: { "content-type": "image/jpeg" } });
  element("toast").hidden = true;
  openPhoto(photo);
  await refreshPod();
}

async function currentPicture() {
  const answer = await ask(`/api/photos/${state.photo.photo_id}/versions/${state.version}`);
  return { blob: await answer.blob(), name: `bombifikator-${state.photo.photo_id.slice(0, 6)}-${state.version}.jpg` };
}

function toBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function save() {
  const { blob, name } = await currentPicture();
  if (android) {
    toast(android.savePhoto(await toBase64(blob), name) ? "Zapisane w galerii" : "Nie udało się zapisać");
    return;
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

async function share() {
  const { blob, name } = await currentPicture();
  if (android) {
    android.sharePhoto(await toBase64(blob), name);
    return;
  }
  const files = [new File([blob], name, { type: "image/jpeg" })];
  if (!navigator.canShare?.({ files })) {
    toast("Ta przeglądarka nie umie udostępniać. Użyj przycisku Zapisz.");
    return;
  }
  await navigator.share({ files }).catch((failure) => {
    if (failure.name !== "AbortError") throw failure;
  });
}

async function again() {
  const previous = state.photo;
  const show = (photo) => {
    if (state.photo?.photo_id !== photo.photo_id) return;
    state.photo = photo;
    drawProgress();
  };
  show({ ...previous, status: "queued", failure: null });
  try {
    show(await askJson(`/api/photos/${previous.photo_id}/versions`, { method: "POST" }));
  } catch (failure) {
    show(previous);
    throw failure;
  }
  await refreshPod();
}

let removalAskedFor = null;

async function remove() {
  const button = element("remove");
  if (removalAskedFor !== state.photo.photo_id) {
    removalAskedFor = state.photo.photo_id;
    button.textContent = "Na pewno? Dotknij drugi raz";
    setTimeout(() => { removalAskedFor = null; button.textContent = "Usuń"; }, 4000);
    return;
  }
  await ask(`/api/photos/${state.photo.photo_id}`, { method: "DELETE" });
  goHome();
}

function goHome() {
  history.replaceState(null, "", "/");
  return guarded(showHome)();
}

function keyFrom(text) {
  return text.match(/klucz=([\w-]+)/)?.[1] ?? text.trim();
}

async function enter(text) {
  const answer = await fetch("/enter", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ key: keyFrom(text) }),
  });
  if (!answer.ok) {
    showScreen("locked");
    toast(answer.status === 401 ? "Ten link nie pasuje." : "Serwis nie odpowiada. Spróbuj za chwilę.");
    return false;
  }
  history.replaceState(null, "", "/");
  return true;
}

async function receiveSharedPhoto() {
  const address = android?.takeSharedPhoto();
  if (address) await send(await (await fetch(address)).blob());
}

async function start() {
  if (location.hash.includes("klucz=") && !(await enter(location.hash))) return;
  const photos = await showHome();
  await refreshPod();
  const linked = photos.find((photo) => `#${photo.photo_id}` === location.hash);
  if (linked) openPhoto(linked);
  await receiveSharedPhoto();
}

element("pod").onclick = guarded(wakePod);
element("take").onclick = () => element("camera-file").click();
element("choose").onclick = () => element("gallery-file").click();
for (const id of ["camera-file", "gallery-file"]) {
  element(id).onchange = guarded(async ({ target }) => {
    const [file] = target.files;
    target.value = "";
    await send(file);
  });
}
element("slider").oninput = ({ target }) => setCut(target.value);
element("back").onclick = goHome;
element("again").onclick = guarded(again);
element("save").onclick = guarded(save);
element("share").onclick = guarded(share);
element("remove").onclick = guarded(remove);
element("unlock").onsubmit = guarded(async (submission) => {
  submission.preventDefault();
  if (await enter(element("secret").value)) await start();
});
window.addEventListener("popstate", guarded(showHome));
window.addEventListener("shared-photo", guarded(receiveSharedPhoto));
setInterval(() => { if (!document.hidden && state.screen !== "locked") refreshPod(); }, POD_REFRESH_MS);
setInterval(() => { if (state.pod?.phase === "ready") drawPod(); }, 1000);
setInterval(guarded(async () => { if (!document.hidden) await refreshPhoto(); }), PHOTO_REFRESH_MS);
guarded(start)();
