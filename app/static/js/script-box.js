// Age gate: every link marked data-age-gate opens the dialog before /promo.
// Without the dialog or without script, the link simply goes to /promo.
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

document.querySelectorAll('[data-age-gate]').forEach(function (link) {
    link.addEventListener('click', showAgeConfirmation);
});

if (ageConfirmationDialog) {
    // A click on the backdrop closes the dialog.
    ageConfirmationDialog.addEventListener('click', function (event) {
        if (event.target === ageConfirmationDialog) ageConfirmationDialog.close();
    });
}
