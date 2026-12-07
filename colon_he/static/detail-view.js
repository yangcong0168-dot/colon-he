(() => {
  const view = document.getElementById("detail-view");
  if (!view) return;
  const viewport = view.querySelector(".detail-viewport");
  const stage = view.querySelector(".detail-stage");
  const labels = view.querySelector(".detail-mask");
  const zoom = view.querySelector("#detail-zoom");
  const opacity = view.querySelector("#detail-opacity");
  const zoomValue = view.querySelector("#zoom-value");
  const opacityValue = view.querySelector("#opacity-value");

  zoom.addEventListener("input", () => {
    // Keep the center of the visible tissue in view while zooming.
    const centerX = (viewport.scrollLeft + viewport.clientWidth / 2) / stage.offsetWidth;
    const centerY = (viewport.scrollTop + viewport.clientHeight / 2) / stage.offsetHeight;
    stage.style.width = (Number(zoom.value) * 100) + "%";
    viewport.scrollLeft = centerX * stage.offsetWidth - viewport.clientWidth / 2;
    viewport.scrollTop = centerY * stage.offsetHeight - viewport.clientHeight / 2;
    zoomValue.value = zoom.value + "×";
  });

  opacity.addEventListener("input", () => {
    labels.style.opacity = Number(opacity.value) / 100;
    opacityValue.value = opacity.value + "%";
  });
})();
