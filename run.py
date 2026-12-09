import os
import sys
import socket
import webbrowser
import threading
import time

def find_free_port(start_port=5000):
    """Finds an open TCP port starting from start_port."""
    port = start_port
    while port < 65535:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
            port += 1
    return 5000

if __name__ == '__main__':
    from app import app
    port = find_free_port(5000)
    url = f"http://127.0.0.1:{port}"

    print("=" * 70)
    print("   [+] CARDIOSENSE : INTELLIGENT HEART DISEASE PREDICTION [+]")
    print("=" * 70)
    print(f"[*] Framework Engine : Flask, Scikit-Learn, XGBoost, SHAP")
    print(f"[*] Algorithms       : XGBoost, Logistic Regression, SVM, Random Forest, KNN")
    print(f"[*] Hyperparameters  : GridSearchCV Tuning & Stratified 5-Fold CV")
    print(f"[*] Explainability   : SHAP (SHapley Additive exPlanations)")
    print(f"[*] Directory        : Nearby Doctors & Cardiology Hospitals Database")
    print(f"[*] Server Listening : {url}")
    print("=" * 70)

    # Optional auto-open browser after 1 second
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='127.0.0.1', port=port, debug=False)
