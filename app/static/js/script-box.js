// Age gate (PROD-5): every link marked data-age-gate opens the dialog before /promo.
// Without the dialog or without script, the link simply goes to /promo.
// Handlers are bound here, not inline, so the Content-Security-Policy can forbid inline scripts (APP-10).
const ageConfirmationDialog = document.getElementById('ageConfirmationDialog');
const ageAsk = document.getElementById('ageAsk');
const ageRefusal = document.getElementById('ageRefusal');

function showAgeConfirmation(event) {
    if (!ageConfirmationDialog || typeof ageConfirmationDialog.showModal !== 'function') return;
    event.preventDefault();
    ageAsk.hidden = false;
    ageRefusal.hidden = true;
    ageConfirmationDialog.showModal();
}

function confirmAge() {
    window.location.href = '/promo';
}

function cancelAgeConfirmation() {
    ageAsk.hidden = true;
    ageRefusal.hidden = false;
    ageRefusal.querySelector('button').focus();
}

function closeAgeConfirmation() {
    ageConfirmationDialog.close();
}

const ageActions = { yes: confirmAge, no: cancelAgeConfirmation, close: closeAgeConfirmation };

document.querySelectorAll('[data-age-gate]').forEach(function (link) {
    link.addEventListener('click', showAgeConfirmation);
});

document.querySelectorAll('[data-age]').forEach(function (button) {
    button.addEventListener('click', ageActions[button.dataset.age]);
});

if (ageConfirmationDialog) {
    // A click on the backdrop closes the dialog.
    ageConfirmationDialog.addEventListener('click', function (event) {
        if (event.target === ageConfirmationDialog) ageConfirmationDialog.close();
    });
}
