document.querySelectorAll("[data-epoch]").forEach(el => {
  const epoch = Number(el.dataset.epoch);
  const date = new Date(epoch * 1000);

  el.textContent = new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short"
  }).format(date);
});