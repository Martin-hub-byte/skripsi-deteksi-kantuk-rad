print("Mencoba Direct Import...")

try:
    # CARA LAMA (Yang Error di tempatmu)
    # import mediapipe as mp
    # solusi = mp.solutions.face_mesh
    
    # CARA BARU (Direct Import - Pasti Jalan)
    from mediapipe.python.solutions import face_mesh
    
    print("BERHASIL! MediaPipe Face Mesh ditemukan.")
    print(face_mesh.FaceMesh)

except Exception as e:
    print(f"GAGAL: {e}")