// ===== Multi-upload =====
const form = document.getElementById("upload-form");
const input = document.getElementById("image-input");
const gallery = document.getElementById("gallery");
const statusEl = document.getElementById("upload-status");
const btnUpload = document.getElementById("btn-upload");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = input.files;
  if (!files || files.length === 0) {
    statusEl.textContent = "Chưa chọn ảnh.";
    return;
  }
  statusEl.textContent = "Đang xử lý...";
  btnUpload.disabled = true;

  const fd = new FormData();
  for (const f of files) fd.append("images", f);

  try {
    const res = await fetch("/upload", { method: "POST", body: fd });
    const data = await res.json();
    gallery.innerHTML = "";
    (data.results || []).forEach((url) => {
      const img = document.createElement("img");
      img.src = url;
      img.className = "thumb";
      gallery.appendChild(img);
    });
    statusEl.textContent = `Xong ${data.results?.length || 0} ảnh.`;
  } catch (err) {
    statusEl.textContent = "Lỗi upload.";
    console.error(err);
  } finally {
    btnUpload.disabled = false;
  }
});

// ===== Webcam (HTML5 getUserMedia + polling) =====
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const btnStart = document.getElementById("btn-start");
const btnStop = document.getElementById("btn-stop");

let stream = null;
let loopId = null;

function setActive(button) {
  // đổi màu nút (Murphy movement vibe)
  [btnStart, btnStop].forEach((b) => b.classList.remove("active"));
  if (button) button.classList.add("active");
}

async function startWebcam() {
  if (stream) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    setActive(btnStart);
    startLoop();
  } catch (err) {
    console.error("Cannot start webcam", err);
  }
}

function stopWebcam() {
  if (loopId) cancelAnimationFrame(loopId);
  loopId = null;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }
  stream = null;
  setActive(btnStop);
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

async function sendFrameAndDraw() {
  // vẽ khung từ server trả về
  // 1) lấy frame từ video -> dataURL
  const tmp = document.createElement("canvas");
  tmp.width = video.videoWidth;
  tmp.height = video.videoHeight;
  const tctx = tmp.getContext("2d");
  tctx.drawImage(video, 0, 0, tmp.width, tmp.height);
  const dataURL = tmp.toDataURL("image/jpeg", 0.8);

  // 2) gọi API
  try {
    const res = await fetch("/api/predict_frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataURL }),
    });
    const data = await res.json();
    // 3) vẽ overlay
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    // nhẹ nhàng overlay bóng mờ
    (data.faces || []).forEach((f) => {
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#22c55e";
      ctx.strokeRect(f.x, f.y, f.w, f.h);
      ctx.fillStyle = "rgba(34,197,94,0.2)";
      ctx.fillRect(f.x, f.y, f.w, 24);
      ctx.fillStyle = "#fff";
      ctx.font = "14px system-ui, sans-serif";
      ctx.fillText(`${f.label} (${f.score})`, f.x + 6, f.y + 16);
    });
  } catch (err) {
    console.error(err);
  }
}

function loop() {
  if (!stream) return;
  sendFrameAndDraw();
  loopId = requestAnimationFrame(loop);
}

function startLoop() {
  if (loopId) return;
  loop();
}

btnStart.addEventListener("click", startWebcam);
btnStop.addEventListener("click", stopWebcam);
