python -c "
import pymupdf
from PIL import Image, ImageDraw

# 1. Sample PDF (Machine Learning Notes)
doc = pymupdf.open()
p1 = doc.new_page()
p1.insert_text((50, 72), 'Deep Learning Optimization Guide\n\nTo prevent overfitting in neural networks, use Dropout layers, L2 weight decay, and Early Stopping during training.')
p2 = doc.new_page()
p2.insert_text((50, 72), 'Vector Embeddings & Cosine Similarity\n\nCosine similarity measures the angle between two L2-normalized dense vectors rather than exact keyword overlap.')
doc.save('data/ml_study_guide.pdf')
doc.close()

# 2. Sample HTML (Saved Web Article with Navigation & Script Noise)
html = '''<html><head><style>body{font-family:sans-serif;}</style></head>
<body><nav>Home | Tutorials | Pricing</nav><script>console.log('tracking_pixel');</script>
<main><h1>Transformer Self-Attention</h1>
<p>Self-attention allows each token in a sequence to weigh the relevance of every other token, enabling parallel context understanding.</p>
</main><footer>Copyright 2026</footer></body></html>'''
with open('data/transformer_article.html', 'w', encoding='utf-8') as f:
    f.write(html)

# 3. Sample Certificate Image (PNG for RapidOCR + Gallery Preview)
img = Image.new('RGB', (800, 400), color=(248, 250, 252))
draw = ImageDraw.Draw(img)
draw.rectangle([20, 20, 780, 380], outline=(30, 64, 175), width=6)
draw.text((180, 80), 'CERTIFICATE OF COMPLETION', fill=(30, 64, 175))
draw.text((140, 160), 'Awarded to: Upendra', fill=(15, 23, 42))
draw.text((140, 220), 'Course: AWS Cloud Practitioner & Serverless Architecture', fill=(15, 23, 42))
draw.text((140, 280), 'Completed: December 2026 | Credential ID: AWS-CP-9921', fill=(71, 85, 105))
img.save('data/aws_cloud_certificate.png')

# 4. Sample Markdown Note
md = '# Personal Tax & Finance Checklist\n\nKeep all Section 80C investment receipts, health insurance PDFs, and home loan statements organized before filing annual returns.'
with open('data/finance_checklist.md', 'w', encoding='utf-8') as f:
    f.write(md)

print('✅ Created 4 sample files inside ./data/:')
print('   1. data/ml_study_guide.pdf')
print('   2. data/transformer_article.html')
print('   3. data/aws_cloud_certificate.png')
print('   4. data/finance_checklist.md')
"
