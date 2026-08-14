document.addEventListener("DOMContentLoaded", () => {
    const steps = [
        "extracting metadata",
        "running facial geometry pass",
        "checking frequency artifacts",
        "cross-referencing model signatures",
        "compiling verdict",
    ];

    const uploadForm = document.getElementById("uploadForm");
    const dropZone = document.getElementById("dz");
    const fileInput = document.getElementById("fi");
    const tabs = Array.from(document.querySelectorAll(".tab"));
    const fmt = document.getElementById("fmt");
    const previewWrap = document.getElementById("pv");
    const previewImg = document.getElementById("pimg");
    const previewVid = document.getElementById("pvid");
    const previewName = document.getElementById("pname");
    const analyzeBtn = document.getElementById("abtn");
    const removeBtn = document.getElementById("removeBtn");
    const uploadView = document.getElementById("upload-view");
    const loadingWrap = document.getElementById("lw");
    const progressBar = document.getElementById("pb");
    const stepsList = document.getElementById("sl");

    if (!uploadForm || !dropZone || !fileInput) return;

    let activeKind = "image";

    function setTab(kind) {
        activeKind = kind;
        tabs.forEach((tab) => tab.classList.toggle("active", tab.dataset.kind === kind));
        fmt.textContent = kind === "image" ? "jpg - png - webp - gif" : "mp4 - mov - webm";
        fileInput.setAttribute("accept", kind === "image" ? "image/*" : "video/*");
        removeFile();
    }

    function showPreview(file) {
        if (!file) return;
        const url = URL.createObjectURL(file);
        previewWrap.classList.add("show");
        previewImg.classList.add("d-none");
        previewVid.classList.add("d-none");
        previewName.textContent = file.name;
        if (file.type.startsWith("video")) {
            previewVid.src = url;
            previewVid.classList.remove("d-none");
        } else {
            previewImg.src = url;
            previewImg.classList.remove("d-none");
        }
        analyzeBtn.style.display = "block";
    }

    function removeFile() {
        fileInput.value = "";
        previewWrap.classList.remove("show");
        analyzeBtn.style.display = "none";
        previewImg.src = "";
        previewVid.src = "";
        previewName.textContent = "";
    }

    tabs.forEach((tab) => tab.addEventListener("click", () => setTab(tab.dataset.kind)));
    dropZone.addEventListener("click", () => fileInput.click());
    removeBtn?.addEventListener("click", removeFile);

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("over"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("over");
        const file = e.dataTransfer.files?.[0];
        if (!file) return;
        fileInput.files = e.dataTransfer.files;
        showPreview(file);
    });
    fileInput.addEventListener("change", (e) => showPreview(e.target.files?.[0]));

    uploadForm.addEventListener("submit", (e) => {
        if (!fileInput.files || fileInput.files.length === 0) {
            e.preventDefault();
            return;
        }
        uploadView.style.display = "none";
        loadingWrap.classList.add("show");
        stepsList.innerHTML = steps
            .map((s, i) => `<div class="step-row" id="s${i}"><div class="step-pip"></div><span>${s}</span></div>`)
            .join("");

        let cur = 0;
        const tick = () => {
            if (cur > 0) {
                const prev = document.getElementById(`s${cur - 1}`);
                prev?.classList.remove("active");
                prev?.classList.add("done");
            }
            if (cur < steps.length) {
                document.getElementById(`s${cur}`)?.classList.add("active");
                progressBar.style.width = `${Math.round(((cur + 1) / steps.length) * 100)}%`;
                cur += 1;
                setTimeout(tick, 350);
            }
        };
        tick();
    });

    setTab(activeKind);
});
