from ultralytics import SAM
import cv2
import numpy as np
import pickle
import torch
import os
#from opencv_module.detect_circles import get_circle_bbox
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, infer_device


class MazeExtraction:

    model_id = "IDEA-Research/grounding-dino-tiny"
    device = infer_device()

    def __init__(self, threshold=0.25, text_threshold=0.2):
        
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device)
        self.threshold = threshold
        self.text_threshold = text_threshold

        self.SAM_MODEL = SAM("/home/anirudh97/Downloads/midterm_2/models/sam2_b.pt")
    
    def predict(self, image, text_labels=[["maze grid detection"]]):
        inputs = self.processor(images=image, text=text_labels, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**inputs)


        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.shape[:2]]
        )
        
        torch.cuda.empty_cache()

        # Synchronize to ensure operations are complete
        torch.cuda.synchronize()

        return results
    
    def order_points(self, pts):
        # pts: (4,2)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).ravel()
        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(diff)]
        bl = pts[np.argmax(diff)]
        return np.array([tl, tr, br, bl], dtype=np.float32)

    def get_object_bounding_box(self, results, target="max", label="maze_grid"):

        result = results[0]

        bboxes = result["boxes"]
        scores = result["scores"]

        boxes = None
        if target == "max":
            if label == "maze_grid":
                roi = bboxes[0]
                boxes = [round(x, 2) for x in roi.tolist()]
            else:
                boxes = [[round(x, 2) for x in box.tolist()] for box in bboxes]
            
        return boxes

    def is_box_inside_mask(self, bbox, mask):
        """
        Check if bounding box is completely inside mask.
        bbox: [x1, y1, x2, y2] or [x, y, width, height]
        mask: 2D binary array (True/1 for valid region)
        """
        bool_ = False

        mask = (mask * 255).astype(np.uint8)

        x1, y1, x2, y2 = bbox  # adjust if format differs
        
        # Extract mask region corresponding to bbox
        mask_region = mask[int(y1):int(y2), int(x1):int(x2)]

        # cv2.imshow("mask_bbox_region_circle", mask_region)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        
        white_pixels = np.sum(mask_region == 255)
        total_pixels = mask_region.size
        ratio = white_pixels / total_pixels
        THRESHOLD = 0.9
        # Check if all pixels in region are True/1

        if ratio >= THRESHOLD and (y2-y1) / mask.shape[0] < 0.25:
            bool_=True
        
        return bool_

    def get_sam_masks(self, image, bounding_box):
        
        results = self.SAM_MODEL(image, bboxes=bounding_box)

        result = results[0]

        masks = result.masks.data

        return masks

    def extract_masked_region(self, image, mask, circle_boxes=None):
        """
        Extract masked region from image, handling rotation only if necessary.
        
        Args:
            image: Original image (H, W, C)
            mask: Binary mask (H, W)
            circle_boxes: List of bounding boxes [[x1,y1,x2,y2], [x1,y1,x2,y2]] in original image coords
        """
        # Find contours
        mask_uint8 = (mask * 255).astype(np.uint8)

        # cv2.imshow("mask", mask_uint8)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None, None, None
        
        # Get the largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Get rotated bounding box
        rect = cv2.minAreaRect(contour)
        x, y, w, h = cv2.boundingRect(contour)

        # Compare areas
        rotated_area = rect[1][0] * rect[1][1]
        axis_aligned_area = w * h

        # If areas are very similar, rotation is not needed
        area_ratio = rotated_area / axis_aligned_area
        needs_rotation = area_ratio < 0.95  # If rotated rect is significantly tighter
        angle = rect[2]
        box = cv2.boxPoints(rect)
        src = self.order_points(box.astype(np.float32)) 
        box = np.intp(box)
        
        # Define rotation threshold (in degrees)
        ROTATION_THRESHOLD = 5.0  # Adjust this value based on your needs
        
        # Check if image needs rotation
        # minAreaRect returns angle in range [-90, 0)
        # If angle is close to 0 or -90, the image is approximately axis-aligned
        #needs_rotation = not (abs(angle) < ROTATION_THRESHOLD or abs(angle + 90) < ROTATION_THRESHOLD)
        
        print(f"Detected angle: {angle:.2f}°, Needs rotation: {needs_rotation}")
        
        if not needs_rotation:
            # No rotation needed - just use axis-aligned bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Crop the image
            warped = image[y:y+h, x:x+w]
            
            # Transform circle boxes by simple translation
            transformed_boxes = None
            if circle_boxes is not None:
                transformed_boxes = []
                for circle_bbox in circle_boxes:
                    if self.is_box_inside_mask(circle_bbox, mask):
                        x1, y1, x2, y2 = circle_bbox
                        
                        # Just translate by the crop offset
                        new_x1 = max(0, int(x1 - x))
                        new_y1 = max(0, int(y1 - y))
                        new_x2 = max(0, int(x2 - x))
                        new_y2 = max(0, int(y2 - y))
                        
                        # Clamp to cropped image bounds    drawn = img.copy()

                        new_x1 = min(new_x1, w)
                        new_y1 = min(new_y1, h)
                        new_x2 = min(new_x2, w)
                        new_y2 = min(new_y2, h)
                        
                        transformed_boxes.append([new_x1, new_y1, new_x2, new_y2])
                
            # Create identity-like transformation matrix for consistency
            #M = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float32)
            offset = (x, y)

            transformed_boxes = sorted(transformed_boxes, key=lambda box: (box[1]))
            return warped, transformed_boxes, offset, needs_rotation
        
        else:
            # Rotation needed - apply perspective transform
            wA = np.linalg.norm(src[2] - src[3])  # BR-BL
            wB = np.linalg.norm(src[1] - src[0])  # TR-TL
            hA = np.linalg.norm(src[1] - src[2])  # TR-BR
            hB = np.linalg.norm(src[0] - src[3])  # TL-BL
            width  = int(round(max(wA, wB)))
            height = int(round(max(hA, hB)))

            
            # Define destination points for perspective transform
            dst_pts = np.array([
                            [0,         0        ],      # TL
                            [width-1,   0        ],      # TR
                            [width-1,   height-1 ],      # BR
                            [0,         height-1 ]       # BL
                        ], dtype=np.float32)

            
            # Get perspective transform matrix
            M = cv2.getPerspectiveTransform(src, dst_pts)
                        
            # Warp the image
            warped = cv2.warpPerspective(image, M, (width, height))

            # Transform circle boxes if provided
            transformed_boxes = None
            if circle_boxes is not None:
                transformed_boxes = []
                for circle_bbox in circle_boxes:
                    if self.is_box_inside_mask(circle_bbox, mask):
                        x1, y1, x2, y2 = circle_bbox
                        # Create points for all 4 corners of the bounding box
                        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                        pts = pts.reshape(-1, 1, 2)
                        
                        # Transform the points
                        transformed_pts = cv2.perspectiveTransform(pts, M)
                        transformed_pts = transformed_pts.reshape(-1, 2)

                        
                        # Get new bounding box from transformed points
                        new_x1 = max(0, int(np.min(transformed_pts[:, 0])))
                        new_y1 = max(0, int(np.min(transformed_pts[:, 1])))
                        new_x2 = min(width, int(np.max(transformed_pts[:, 0])))
                        new_y2 = min(height, int(np.max(transformed_pts[:, 1])))
                        
                        if new_x1 != 0 or new_y1 != 0:

                            transformed_boxes.append([new_x1, new_y1, new_x2, new_y2])

            transformed_boxes = sorted(transformed_boxes, key=lambda box: (box[1]))
            return warped, transformed_boxes, M, needs_rotation

    def run_extraction(self, image_path):
        
        circle_bboxes = []
        warped_maze = None
        M = None
        transformed_bboxes = None

        if os.path.exists(image_path):
            
            img = cv2.imread(image_path)

            result = self.predict(image=img)
            maze_bbox = self.get_object_bounding_box(result, target="max")
            maze_masks = self.get_sam_masks(image=img, bounding_box=maze_bbox)

            draw = img.copy()

            circle_result = self.predict(image=img, text_labels=[["color circles"]])
            print("circle_bboxes", circle_result[0]["boxes"])
            circle_bboxes = self.get_object_bounding_box(circle_result, label="colored_circle")
            #drawn_circ, circle_bboxes = get_circle_bbox(img)
            warped, transformed_bboxes, M, needs_rotation = self.extract_masked_region(image=img, mask=maze_masks[0].cpu().numpy(), circle_boxes=circle_bboxes)
            draw = warped.copy()
            for box_t in transformed_bboxes:
                x1, y1, x2, y2 = map(int, box_t)
                draw = cv2.rectangle(draw, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Save image with bounding boxes
            cv2.imwrite("/home/anirudh97/Downloads/midterm_2/maze.png", warped)
        
            cv2.imwrite("/home/anirudh97/Downloads/midterm_2/bboxes_drawn.png", draw)
        
            final_res = {"warped_maze": warped, "transformed_bboxes": transformed_bboxes, "transformation_matrix": M, "circle_bbox_original": circle_bboxes, "rotation":needs_rotation}

            pickle.dump(final_res, open("maze_extraction.pkl", "wb"))

            return final_res
        

if __name__ == "__main__":

    maze_extractor = MazeExtraction()

    image_path = r"/home/anirudh97/Downloads/midterm_2/frame.png"

    # img = cv2.imread(image_path)
    # new_img = cv2.resize(img, (640, 480))
    # cv2.imwrite("/home/anirudh97/Downloads/midterm_2/opencv_module/imgs_to_test/maze_testcase_final.png",new_img)

    print(maze_extractor.run_extraction(image_path))
    