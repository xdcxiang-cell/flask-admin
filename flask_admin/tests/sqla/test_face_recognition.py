import os
import tempfile
import unittest
from PIL import Image, ImageDraw
from admin.models import User

class TestFaceRecognition(unittest.TestCase):
    def test_face_recognition(self):
        # 创建一个简单的测试图像
        img = Image.new('RGB', (100, 100), color='white')
        draw = ImageDraw.Draw(img)
        draw.ellipse((25, 25, 75, 75), fill='black')  # 画一个简单的人脸
        
        # 保存图像到临时文件
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img.save(f, format='JPEG')
            temp_image_path = f.name
        
        try:
            # 测试人脸识别功能
            face_encoding = User.recognize_face(temp_image_path)
            self.assertIsNotNone(face_encoding)
            self.assertEqual(len(face_encoding), 128)  # face_recognition库生成的编码是128维的
        finally:
            # 删除临时文件
            os.unlink(temp_image_path)

if __name__ == '__main__':
    unittest.main()