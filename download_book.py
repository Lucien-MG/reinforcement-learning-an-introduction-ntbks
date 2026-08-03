import os
from urllib.request import Request, urlretrieve

# URL to download
pdf_url = "https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf"

# Output filename
output_filename = "SuttonBartoIPRLBook2ndEd.pdf"

def download_pdf(url, destination):
    print(f"Downloading from: {url}")

    # Custom headers to mimic a web browser (prevents some servers from blocking the request)
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

    try:
        req = Request(url, headers=headers)
        # urlretrieve downloads the file directly to the specified path across Windows, macOS, and Linux
        urlretrieve(url, destination)
        print(f"Success! File saved to: {os.path.abspath(destination)}")
    except Exception as e:
        print(f"Download failed: {e}")

if __name__ == "__main__":
    download_pdf(pdf_url, output_filename)
