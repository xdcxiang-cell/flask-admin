import os
import tempfile
import unittest
from PIL import Image, ImageDraw
from admin.models import User
from admin import app, db

class TestFaceRecognition(unittest.TestCase):
    def setUp(self):
        # Create a test app context
        self.app = app
        self.app.config['TESTING'] = True
        self.app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
        self.client = self.app.test_client()
        
        with self.app.app_context():
            db.create_all()
    
    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
    
    def test_face_recognition(self):
        # Create a simple test image with a face
        img = Image.new('RGB', (100, 100), color='white')
        draw = ImageDraw.Draw(img)
        draw.ellipse((25, 25, 75, 75), fill='black')  # Simple face
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img.save(f, format='JPEG')
            temp_image_path = f.name
        
        try:
            # Test face recognition
            face_encoding = User.recognize_face(temp_image_path)
            self.assertIsNotNone(face_encoding)
            self.assertEqual(len(face_encoding), 128)  # Face encoding should be 128-dimensional
        finally:
            os.unlink(temp_image_path)

if __name__ == '__main__':
    unittest.main()