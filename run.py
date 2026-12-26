"""Start the local server and open RoadCare once it is healthy."""
import threading, time, webbrowser, urllib.request
import uvicorn
def open_browser():
    for _ in range(60):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=1): pass
            webbrowser.open('http://127.0.0.1:8000');return
        except Exception: time.sleep(.5)
if __name__=='__main__':
    threading.Thread(target=open_browser,daemon=True).start()
    uvicorn.run('backend.main:app',host='127.0.0.1',port=8000,log_level='info')
