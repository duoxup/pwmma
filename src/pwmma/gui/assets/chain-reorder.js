// Dash rebuilds the row components when their order or type changes. Delegate
// events to the document and let the chain editor apply each move to its store.
(() => {
    const rowSelector = "#chain-rows .chain-row";
    let source = null;
    let marker = null;

    function clearMarker() {
        if (marker) marker.classList.remove("drop-before", "drop-after");
        marker = null;
    }

    function move(from, to, after) {
        window.dash_clientside.set_props("chain-move", {
            data: {source: from.dataset.rowId, target: to.dataset.rowId, after}
        });
    }

    document.addEventListener("dragstart", event => {
        const grip = event.target.closest(".chain-grip");
        if (!grip) return;
        source = grip.closest(rowSelector);
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData("text/plain", source.dataset.rowId);
        event.dataTransfer.setDragImage(source, 10, source.offsetHeight / 2);
    });

    document.addEventListener("dragover", event => {
        if (!source) return;
        const row = event.target.closest(rowSelector);
        clearMarker();
        if (!row) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = "move";
        if (row === source) return;
        const bounds = row.getBoundingClientRect();
        row.classList.add(event.clientY >= bounds.top + bounds.height / 2 ? "drop-after" : "drop-before");
        marker = row;
    });

    document.addEventListener("drop", event => {
        if (!source) return;
        const row = event.target.closest(rowSelector);
        if (row) {
            event.preventDefault();
            if (row !== source) {
                const bounds = row.getBoundingClientRect();
                move(source, row, event.clientY >= bounds.top + bounds.height / 2);
            }
        }
        clearMarker();
        source = null;
    });

    document.addEventListener("dragend", () => {
        clearMarker();
        source = null;
    });

    document.addEventListener("keydown", event => {
        if (!event.target.matches(".chain-grip")) return;
        if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
        event.preventDefault();
        const row = event.target.closest(rowSelector);
        const down = event.key === "ArrowDown";
        const adjacent = down ? row.nextElementSibling : row.previousElementSibling;
        if (adjacent) move(row, adjacent, down);
    });
})();
