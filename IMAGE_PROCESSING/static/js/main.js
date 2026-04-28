// Show a local preview as soon as the user selects an image file.
function updatePreview(input) {
    const targetId = input.dataset.previewTarget;
    const previewElement = document.getElementById(targetId);

    if (!previewElement) {
        return;
    }

    previewElement.innerHTML = "";

    const file = input.files && input.files[0];
    if (!file) {
        previewElement.innerHTML = "<p>No image selected yet.</p>";
        return;
    }

    const image = document.createElement("img");
    image.alt = "Selected image preview";
    image.src = URL.createObjectURL(file);
    image.onload = () => URL.revokeObjectURL(image.src);
    previewElement.appendChild(image);
}

// Keep the numeric label in sync with each slider's current value.
function syncRangeOutput(rangeInput) {
    const outputId = rangeInput.dataset.rangeOutput;
    const outputElement = document.getElementById(outputId);
    if (outputElement) {
        outputElement.textContent = rangeInput.value;
    }
}

document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("input[type='file'][data-preview-target]").forEach((input) => {
        input.addEventListener("change", () => updatePreview(input));
    });

    document.querySelectorAll("input[type='range'][data-range-output]").forEach((input) => {
        syncRangeOutput(input);
        input.addEventListener("input", () => syncRangeOutput(input));
    });
});
