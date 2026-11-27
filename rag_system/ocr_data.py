"""
OCR and Code Block Knowledge Base for BCS-353 Web Designing Lab Manual
=====================================================================
Contains the code listings extracted from the PDF screenshots so that
the RAG pipeline can index and retrieve exact code implementations.
"""

LAB_CODE_MODULES = [
    {
        "experiment_no": 1,
        "filename": "index.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Online Book Store</title>
</head>
<!-- Window is divided into two rows: top frame and the rest -->
<frameset rows="18%, *" border="2">
  <frame src="top.html" name="topFrame" noresize scrolling="no">
  <!-- Second row is divided into two columns: left and right -->
  <frameset cols="18%, *">
    <frame src="left.html" name="leftFrame" noresize>
    <frame src="home.html" name="mainFrame">
  </frameset>
  <noframes>
    <body>Sorry, your browser does not support frames.</body>
  </noframes>
</frameset>
</html>"""
    },
    {
        "experiment_no": 1,
        "filename": "top.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Top Frame</title>
  <link rel="stylesheet" href="style.css">
</head>
<body class="topbar">
  <img src="images/logo.png" alt="Logo" class="logo">
  <h2>Hi-Tech Institute of Engineering & Technology</h2>
  <p class="tagline">Online Book Store</p>
  <!-- target="mainFrame" opens the page in the right frame -->
  <a href="home.html" target="mainFrame">Home</a> |
  <a href="login.html" target="mainFrame">Login</a> |
  <a href="registration.html" target="mainFrame">Registration</a> |
  <a href="catalogue.html" target="mainFrame">Catalogue</a> |
  <a href="cart.html" target="mainFrame">Cart</a>
</body>
</html>"""
    },
    {
        "experiment_no": 1,
        "filename": "left.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Left Frame</title>
  <link rel="stylesheet" href="style.css">
</head>
<body class="sidebar">
  <h3>Branches</h3>
  <ul>
    <li><a href="cse.html" target="mainFrame">CSE</a></li>
    <li><a href="ece.html" target="mainFrame">ECE</a></li>
    <li><a href="eee.html" target="mainFrame">EEE</a></li>
    <li><a href="civil.html" target="mainFrame">CIVIL</a></li>
  </ul>
</body>
</html>"""
    },
    {
        "experiment_no": 1,
        "filename": "style.css",
        "language": "css",
        "code": """/* style.css - common stylesheet of the Online Book Store */
body {
  font-family: Verdana, Arial, sans-serif;
  font-size: 15px;
  color: #263238;
  margin: 15px 25px;
}
h2, h3 { color: #00695c; }
.topbar { background-color: #b2dfdb; text-align: center; margin: 0; padding: 8px; }
.topbar .logo { float: left; width: 75px; height: 75px; margin-left: 20px; }
.sidebar { background-color: #e0f2f1; margin: 0; padding: 10px 18px; }
.sidebar ul { list-style-type: none; padding: 0; }
.sidebar li { margin-bottom: 16px; }
a { color: #00695c; font-weight: bold; text-decoration: none; }
a:hover { color: #e65100; text-decoration: underline; }
.books { border-collapse: collapse; }
.books th, .books td { border: 1px solid #546e7a; padding: 6px 14px; }
.books th { background-color: #b2dfdb; }
input[type="submit"], input[type="reset"], button {
  background-color: #00695c; color: white; border: none; border-radius: 4px; padding: 7px 16px; cursor: pointer;
}"""
    },
    {
        "experiment_no": 2,
        "filename": "login.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Login</title>
  <link rel="stylesheet" href="style.css">
  <style>
    .login-box {
      width: 360px; margin: 25px auto; padding: 15px 25px;
      border: 2px solid #00695c; border-radius: 8px; background-color: #f1faf9;
    }
    .login-box h2 { text-align: center; margin-top: 5px; }
    .login-box td { padding: 7px 4px; }
    .login-box input[type="text"], .login-box input[type="password"] { width: 190px; padding: 5px; }
  </style>
</head>
<body>
  <div class="login-box">
    <h2>Login Page</h2>
    <form name="loginForm">
      <table>
        <tr>
          <td>User Name :</td>
          <td><input type="text" name="uname" placeholder="Enter user name"></td>
        </tr>
        <tr>
          <td>Password :</td>
          <td><input type="password" name="pwd" placeholder="Enter password"></td>
        </tr>
        <tr>
          <td></td>
          <td>
            <input type="submit" value="Submit">
            <input type="reset" value="Reset">
          </td>
        </tr>
      </table>
    </form>
    <p>New user? <a href="registration.html">Register here</a></p>
  </div>
</body>
</html>"""
    },
    {
        "experiment_no": 3,
        "filename": "catalogue.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Catalogue</title>
  <link rel="stylesheet" href="style.css">
  <style>
    .books img { width: 62px; height: 84px; }
    .books td { text-align: center; }
    .price { color: #c62828; font-weight: bold; }
    .price, button { white-space: nowrap; }
  </style>
</head>
<body>
  <h2>Book Catalogue</h2>
  <table class="books">
    <tr>
      <th>Cover Page</th><th>Book Name</th><th>Author</th><th>Publisher</th><th>Price</th><th>Cart</th>
    </tr>
    <tr>
      <td><img src="images/letusc.png" alt="Let Us C"></td>
      <td>Let Us C</td><td>Yashavant Kanetkar</td><td>BPB Publications</td>
      <td class="price">₹ 350</td><td><button>Add to Cart</button></td>
    </tr>
    <tr>
      <td><img src="images/webtech.png" alt="Web Technologies"></td>
      <td>Web Technologies</td><td>Uttam K. Roy</td><td>Oxford University Press</td>
      <td class="price">₹ 560</td><td><button>Add to Cart</button></td>
    </tr>
    <tr>
      <td><img src="images/dsc.png" alt="Data Structures"></td>
      <td>Data Structures Using C</td><td>Reema Thareja</td><td>Oxford University Press</td>
      <td class="price">₹ 495</td><td><button>Add to Cart</button></td>
    </tr>
    <tr>
      <td><img src="images/networks.png" alt="Computer Networks"></td>
      <td>Computer Networks</td><td>Andrew S. Tanenbaum</td><td>Pearson Education</td>
      <td class="price">₹ 695</td><td><button>Add to Cart</button></td>
    </tr>
  </table>
</body>
</html>"""
    },
    {
        "experiment_no": 4,
        "filename": "cart.html",
        "language": "html",
        "code": """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Cart</title>
  <link rel="stylesheet" href="style.css">
  <style>
    .books td { text-align: center; }
    .total td { font-weight: bold; background-color: #e0f2f1; }
    .actions { margin-top: 20px; }
  </style>
</head>
<body>
  <h2>My Cart</h2>
  <table class="books">
    <tr>
      <th>S.No.</th><th>Book Name</th><th>Price</th><th>Quantity</th><th>Amount</th>
    </tr>
    <tr>
      <td>1</td><td>Let Us C</td><td>₹ 350</td><td>2</td><td>₹ 700</td>
    </tr>
    <tr>
      <td>2</td><td>Web Technologies</td><td>₹ 560</td><td>1</td><td>₹ 560</td>
    </tr>
    <tr>
      <td>3</td><td>Computer Networks</td><td>₹ 695</td><td>1</td><td>₹ 695</td>
    </tr>
    <tr class="total">
      <td colspan="4">Total Amount</td><td>₹ 1955</td>
    </tr>
  </table>
  <div class="actions">
    <a href="catalogue.html">&larr; Continue Shopping</a> &nbsp;&nbsp;
    <button>Place Order</button>
  </div>
</body>
</html>"""
    },
    {
        "experiment_no": 6,
        "filename": "validate.js",
        "language": "javascript",
        "code": """// validate.js - checks Name and Password of the registration form
function validateForm() {
  var name = document.regForm.uname.value.trim();
  var pwd = document.regForm.pwd.value;
  var onlyLetters = /^[A-Za-z ]+$/; // alphabets and space only

  if (name == "") {
    alert("Please enter your Name");
    document.regForm.uname.focus();
    return false;
  }
  if (!onlyLetters.test(name)) {
    alert("Name should contain alphabets only");
    document.regForm.uname.focus();
    return false;
  }
  if (name.length < 6) {
    alert("Name must have at least 6 characters");
    document.regForm.uname.focus();
    return false;
  }
  if (pwd.length < 6) {
    alert("Password must have at least 6 characters");
    document.regForm.pwd.focus();
    return false;
  }

  alert("Name and Password are valid. Registered successfully!");
  return true;
}"""
    },
    {
        "experiment_no": 7,
        "filename": "validate.js (updated)",
        "language": "javascript",
        "code": """// validate.js - checks Name, Password, E-mail id and Phone Number
function validateForm() {
  var f = document.regForm;
  var name = f.uname.value.trim();
  var pwd = f.pwd.value;
  var email = f.email.value.trim();
  var phone = f.phone.value.trim();

  var onlyLetters = /^[A-Za-z ]+$/;
  var emailPattern = /^[A-Za-z0-9._-]+@[A-Za-z0-9-]+\\.[A-Za-z]{2,}$/;
  var phonePattern = /^[0-9]{10}$/; // exactly 10 digits

  // Check Name and Password
  if (!onlyLetters.test(name) || name.length < 6) {
    alert("Name should have only alphabets and at least 6 letters");
    f.uname.focus();
    return false;
  }
  if (pwd.length < 6) {
    alert("Password must have at least 6 characters");
    f.pwd.focus();
    return false;
  }
  // Check E-mail id
  if (!emailPattern.test(email)) {
    alert("Enter a valid E-mail id like name@domain.com");
    f.email.focus();
    return false;
  }
  // Check Phone Number
  if (!phonePattern.test(phone)) {
    alert("Phone Number must contain exactly 10 digits");
    f.phone.focus();
    return false;
  }

  alert("All details are valid. Registered successfully!");
  return true;
}"""
    },
    {
        "experiment_no": 9,
        "filename": "repeat.css",
        "language": "css",
        "code": """/* repeat.css - CSS background-repeat and link states */
body { font-family: Verdana, sans-serif; margin: 20px 40px; }
h2 { color: #00695c; }
.box {
  display: inline-block; width: 200px; height: 130px; margin: 8px;
  border: 2px solid #455a64; background-image: url("images/flower.png");
  font-weight: bold; vertical-align: top;
}
.box span { background-color: white; padding: 2px 6px; }
#b1 { background-repeat: repeat; }
#b2 { background-repeat: repeat-x; }
#b3 { background-repeat: repeat-y; }
#b4 { background-repeat: no-repeat; background-position: center; }

/* Link pseudo-classes must follow LoVe HAte order: link, visited, hover, active */
a:link { color: #1565c0; }
a:visited { color: #6a1b9a; }
a:hover { color: #d84315; background-color: #fff3e0; text-decoration: underline; }
a:active { color: #2e7d32; }"""
    },
    {
        "experiment_no": 10,
        "filename": "quiz.js",
        "language": "javascript",
        "code": """// quiz.js - checks questionnaire answers and calculates score
var key = [
  { name: "q1", answer: "h1" },
  { name: "q2", answer: "href" },
  { name: "q3", answer: "color" },
  { name: "q4", answer: "String, Number, Boolean" },
  { name: "q5", answer: "Cascading Style Sheets" }
];

function checkAnswers() {
  var student = document.quiz.student.value.trim();
  if (student == "") {
    alert("Please enter your name");
    return false;
  }
  var score = 0;
  for (var i = 0; i < key.length; i++) {
    var given = getAnswer(key[i].name);
    var ok = given.toLowerCase() == key[i].answer.toLowerCase();
    if (ok) score++;
  }
  var percent = (score / key.length) * 100;
  var remark = percent >= 60 ? "Good, keep it up." : "Keep practising.";
  document.getElementById("score").textContent = student + ", you scored " + score + " out of " + key.length + " (" + percent + "%). " + remark;
  document.getElementById("result").style.display = "block";
  return false;
}"""
    }
]

