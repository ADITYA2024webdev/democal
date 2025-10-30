#!/usr/bin/env python3
"""
Convert DemoCal presentation from Markdown to PDF.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages for PDF conversion."""
    packages = [
        'markdown',
        'pdfkit',
        'weasyprint',
        'reportlab'
    ]
    
    for package in packages:
        try:
            __import__(package)
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"📦 Installing {package}...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", package], 
                             check=True, capture_output=True)
                print(f"✅ {package} installed successfully")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {package}: {e}")

def convert_markdown_to_html(md_file, html_file):
    """Convert Markdown to HTML with styling."""
    try:
        import markdown
        
        # Read markdown content
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert to HTML with extensions
        html = markdown.markdown(
            md_content,
            extensions=['tables', 'fenced_code', 'toc']
        )
        
        # Add CSS styling for presentation
        styled_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>DemoCal Presentation</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            margin: 40px;
            color: #333;
            background: white;
        }}
        
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            page-break-before: always;
            margin-top: 50px;
        }}
        
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        
        h3 {{
            color: #7f8c8d;
        }}
        
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        
        th {{
            background-color: #f8f9fa;
            font-weight: bold;
        }}
        
        code {{
            background-color: #f4f4f4;
            padding: 2px 4px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
        
        pre {{
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
        }}
        
        .slide {{
            page-break-after: always;
            min-height: 800px;
        }}
        
        ul, ol {{
            margin: 15px 0;
            padding-left: 30px;
        }}
        
        li {{
            margin: 8px 0;
        }}
        
        strong {{
            color: #2c3e50;
        }}
        
        em {{
            color: #e74c3c;
        }}
        
        blockquote {{
            border-left: 4px solid #3498db;
            margin: 20px 0;
            padding: 10px 20px;
            background-color: #f8f9fa;
        }}
        
        .highlight {{
            background-color: #fff3cd;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }}
        
        @media print {{
            body {{
                margin: 20px;
            }}
            
            h1 {{
                page-break-before: always;
            }}
        }}
    </style>
</head>
<body>
{html}
</body>
</html>
"""
        
        # Write HTML file
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(styled_html)
        
        print(f"✅ HTML created: {html_file}")
        return True
        
    except Exception as e:
        print(f"❌ Error converting to HTML: {e}")
        return False

def convert_html_to_pdf_weasyprint(html_file, pdf_file):
    """Convert HTML to PDF using WeasyPrint."""
    try:
        from weasyprint import HTML, CSS
        
        # Custom CSS for better PDF formatting
        css = CSS(string="""
            @page {
                size: A4;
                margin: 2cm;
            }
            
            h1 {
                page-break-before: always;
            }
            
            .slide {
                page-break-after: always;
            }
        """)
        
        HTML(filename=html_file).write_pdf(pdf_file, stylesheets=[css])
        print(f"✅ PDF created with WeasyPrint: {pdf_file}")
        return True
        
    except Exception as e:
        print(f"❌ WeasyPrint failed: {e}")
        return False

def convert_html_to_pdf_pdfkit(html_file, pdf_file):
    """Convert HTML to PDF using pdfkit."""
    try:
        import pdfkit
        
        options = {
            'page-size': 'A4',
            'margin-top': '0.75in',
            'margin-right': '0.75in',
            'margin-bottom': '0.75in',
            'margin-left': '0.75in',
            'encoding': "UTF-8",
            'no-outline': None,
            'enable-local-file-access': None
        }
        
        pdfkit.from_file(html_file, pdf_file, options=options)
        print(f"✅ PDF created with pdfkit: {pdf_file}")
        return True
        
    except Exception as e:
        print(f"❌ pdfkit failed: {e}")
        return False

def main():
    """Main conversion function."""
    print("🍎 DemoCal Presentation PDF Converter")
    print("=" * 50)
    
    # File paths
    md_file = "DemoCal_PDF_Presentation.md"
    html_file = "DemoCal_Presentation.html"
    pdf_file = "DemoCal_Presentation.pdf"
    
    # Check if markdown file exists
    if not Path(md_file).exists():
        print(f"❌ Markdown file not found: {md_file}")
        return False
    
    # Install requirements
    print("📦 Installing required packages...")
    install_requirements()
    
    # Convert to HTML
    print("\n🔄 Converting Markdown to HTML...")
    if not convert_markdown_to_html(md_file, html_file):
        return False
    
    # Try different PDF conversion methods
    print("\n🔄 Converting HTML to PDF...")
    
    # Method 1: WeasyPrint (recommended)
    if convert_html_to_pdf_weasyprint(html_file, pdf_file):
        print(f"\n🎉 Success! PDF created: {pdf_file}")
        return True
    
    # Method 2: pdfkit (fallback)
    print("🔄 Trying alternative method...")
    if convert_html_to_pdf_pdfkit(html_file, pdf_file):
        print(f"\n🎉 Success! PDF created: {pdf_file}")
        return True
    
    # Manual instructions if both fail
    print("\n📝 Automatic conversion failed. Manual options:")
    print(f"1. Open {html_file} in your browser")
    print("2. Press Ctrl+P (Cmd+P on Mac)")
    print("3. Select 'Save as PDF'")
    print("4. Save as DemoCal_Presentation.pdf")
    
    return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ PDF conversion completed successfully!")
    else:
        print("\n⚠️  Please use manual conversion method.")
