function showAgeConfirmation(event) {
    event.preventDefault();
    var ageConfirmationDialog = document.getElementById('ageConfirmationDialog');
    ageConfirmationDialog.classList.add('open');
}

function confirmAge() {
    var ageConfirmationDialog = document.getElementById('ageConfirmationDialog');
    ageConfirmationDialog.classList.remove('open');
    window.location.href = "/promo";
}

function cancelAgeConfirmation() {
    var ageConfirmationDialog = document.getElementById('ageConfirmationDialog');
    ageConfirmationDialog.classList.remove('open');

}

const promoLink = document.getElementById('promoLink');
const ageConfirmationDialog = document.getElementById('ageConfirmationDialog');

promoLink.addEventListener('click', showAgeConfirmation);

const dialog = document.getElementById('ageConfirmationDialog');
dialog.addEventListener("click", function(event) {
    if (event.target === dialog) {
        dialog.classList.remove('open');
    }
});


