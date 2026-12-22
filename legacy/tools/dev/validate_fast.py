"""Fast interactive validator for S6 event candidates."""
import cv2
import csv
from pathlib import Path

def main():
    csv_path = Path("docs/validation/checklist.csv")
    img_dir = Path("docs/validation")
    
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run validate_s6_events.py first.")
        return

    # Load CSV
    rows = []
    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)
            
    # Filter unvalidated
    unvalidated = [r for r in rows if not r.get('is_true_event', '').strip()]
    
    if not unvalidated:
        print("All events are already validated! 🎉")
        return
        
    print(f"Found {len(unvalidated)} unvalidated events.")
    print("-" * 40)
    print("Controls:")
    print("  [1] or [y]  = True (Valid event)")
    print("  [0] or [n]  = False (False positive)")
    print("  [s] or [ ]  = Skip (Leave unvalidated for now)")
    print("  [q] or [Esc]= Quit and save progress")
    print("-" * 40)
    
    validated_count = 0
    
    for i, row in enumerate(unvalidated):
        img_path = img_dir / row['image_file']
        
        if not img_path.exists():
            print(f"Warning: Image not found {img_path}")
            continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            continue
            
        # Resize if too tall
        h, w = img.shape[:2]
        if h > 900:
            scale = 900 / h
            img = cv2.resize(img, (int(w * scale), 900))
            
        window_name = f"Validator ({i+1}/{len(unvalidated)})"
        cv2.imshow(window_name, img)
        
        print(f"\n[{i+1}/{len(unvalidated)}] {row['cls'].upper()} | {row['side']} | {row['shot_id']} (frame {row['frame']})")
        
        while True:
            # Check if window was closed manually
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("\nWindow closed. Saving and quitting...")
                key = ord('q')
            else:
                key = cv2.waitKey(0) & 0xFF
            
            if key == ord('1') or key == ord('y'):
                row['is_true_event'] = '1'
                validated_count += 1
                print("  -> Marked TRUE ✅")
                break
            elif key == ord('0') or key == ord('n'):
                row['is_true_event'] = '0'
                validated_count += 1
                print("  -> Marked FALSE ❌")
                break
            elif key == ord('s') or key == ord(' '):
                print("  -> Skipped ⏭️")
                break
            elif key == ord('q') or key == 27: # 27 is Esc
                print("\nQuitting and saving...")
                cv2.destroyAllWindows()
                
                # Save progress immediately
                with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"Saved {validated_count} new validations to {csv_path}")
                return
                
        cv2.destroyAllWindows()
        
    # Final save
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        
    print("\n" + "="*40)
    print("VALIDATION COMPLETE! 🎉")
    print(f"Validated {validated_count} events in this session.")
    
    # Quick summary
    true_count = sum(1 for r in rows if r.get('is_true_event') == '1')
    false_count = sum(1 for r in rows if r.get('is_true_event') == '0')
    skip_count = sum(1 for r in rows if not r.get('is_true_event', '').strip())
    
    print(f"\nFINAL TALLY:")
    print(f"  Total True:  {true_count}")
    print(f"  Total False: {false_count}")
    print(f"  Skipped:     {skip_count}")
    print(f"\nResults saved to {csv_path}")

if __name__ == "__main__":
    main()
