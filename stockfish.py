import os

import modal
app = modal.App("chess-training-stockfish")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("stockfish", "zstd")
    .pip_install(
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "python-chess>=1.999",
        "tqdm>=4.65.0",
        "requests>=2.31.0",
        "zstandard>=0.22.0",
    )
)

volume = modal.Volume.from_name("chess-models", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    memory=32768,
    timeout=7200,
    cpu=8,
    volumes={"/models": volume},
)
def train_chess_model(
    num_samples: int = 20000,
    epochs: int = 50,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    use_pgn: bool = False,
    pgn_url: str = None,
    max_games: int = 5000,
    stockfish_depth: int = 15,
    stockfish_time: float = 0.05,
    continue_from: str = None,
    min_elo: int = 1800,
    early_stopping_patience: int = 10,
    num_workers: int = 4,
    sample_rate: int = 3,
):

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import chess
    import chess.pgn
    import chess.engine
    import numpy as np
    from tqdm import tqdm
    import io
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    try:
        engine = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
        engine.configure({"Threads": 2, "Hash": 128})
        print(f"✓ Stockfish initialized")
        print(f"  Depth: {stockfish_depth}")
        print(f"  Time per position: {stockfish_time}s")
    except Exception as e:
        print(f"✗ Could not initialize Stockfish: {e}")
        print("Falling back to material evaluation")
        engine = None
    
    class ChessEvaluationNet(nn.Module):
        def __init__(self, input_size=840, hidden_sizes=[512, 256, 128]):
            super(ChessEvaluationNet, self).__init__()
            
            layers = []
            prev_size = input_size
            
            for hidden_size in hidden_sizes:
                layers.append(nn.Linear(prev_size, hidden_size))
                layers.append(nn.BatchNorm1d(hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.3))
                prev_size = hidden_size
            
            layers.append(nn.Linear(prev_size, 1))
            layers.append(nn.Tanh())
            
            self.network = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.network(x)
    
    class BoardEncoder:
        def __init__(self):
            self.piece_to_idx = {
                'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
                'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
            }
        
        def encode_board(self, board):
            features = np.zeros(840, dtype=np.float32)
            
            for square in range(64):
                piece = board.piece_at(square)
                if piece:
                    piece_type = piece.piece_type
                    color_offset = 0 if piece.color else 6
                    plane_idx = color_offset + piece_type - 1
                    features[plane_idx * 64 + square] = 1.0

            for square in range(64):
                attackers_white = len(board.attackers(True, square))
                attackers_black = len(board.attackers(False, square))
                features[768 + square] = (attackers_white - attackers_black) / 10.0
            
            features[832] = 1.0 if board.is_check() else 0.0
            features[833] = 1.0 if board.is_checkmate() else 0.0
            features[834] = 1.0 if board.is_stalemate() else 0.0
            features[835] = 1.0 if board.is_insufficient_material() else 0.0
            features[836] = 1.0 if board.can_claim_threefold_repetition() else 0.0
            features[837] = 1.0 if board.can_claim_fifty_moves() else 0.0
            features[838] = 1.0 if board.turn else 0.0
            features[839] = min(len(board.move_stack) / 100.0, 1.0)
            
            return features
    
    class ChessDataset(Dataset):
        def __init__(self, positions, evaluations):
            self.positions = positions
            self.evaluations = evaluations
        
        def __len__(self):
            return len(self.positions)
        
        def __getitem__(self, idx):
            return (
                torch.from_numpy(self.positions[idx]),
                torch.tensor([self.evaluations[idx]], dtype=torch.float32)
            )
    
    def get_stockfish_eval(board, engine, depth, time_limit):
        """Get Stockfish evaluation for a position"""
        try:
            info = engine.analyse(
                board, 
                chess.engine.Limit(depth=depth, time=time_limit)
            )
            
            score = info["score"].relative
            
            if score.is_mate():
                mate_in = score.mate()
                if mate_in > 0:
                    eval_score = 1.0
                else:
                    eval_score = -1.0
            else:
                cp = score.score()
                eval_score = np.tanh(cp / 300.0)
            
            return eval_score
        except Exception as e:
            return get_material_eval(board)
    
    def get_material_eval(board):

        eval_score = sum([
            len(board.pieces(chess.PAWN, chess.WHITE)) * 1,
            len(board.pieces(chess.KNIGHT, chess.WHITE)) * 3,
            len(board.pieces(chess.BISHOP, chess.WHITE)) * 3,
            len(board.pieces(chess.ROOK, chess.WHITE)) * 5,
            len(board.pieces(chess.QUEEN, chess.WHITE)) * 9,
        ]) - sum([
            len(board.pieces(chess.PAWN, chess.BLACK)) * 1,
            len(board.pieces(chess.KNIGHT, chess.BLACK)) * 3,
            len(board.pieces(chess.BISHOP, chess.BLACK)) * 3,
            len(board.pieces(chess.ROOK, chess.BLACK)) * 5,
            len(board.pieces(chess.QUEEN, chess.BLACK)) * 9,
        ])
        return np.tanh(eval_score / 10.0)
    
    def generate_sample_data_with_stockfish(num_samples):
        
        encoder = BoardEncoder()
        positions = []
        evaluations = []
        
        games_to_play = num_samples // 20
        
        for game_idx in tqdm(range(games_to_play), desc="Playing games"):
            board = chess.Board()
            move_count = 0
            
            while not board.is_game_over() and move_count < 80:
                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    break
                
                move = legal_moves[np.random.randint(len(legal_moves))]
                board.push(move)
                move_count += 1
                
                should_sample = False
                if move_count <= 15:
                    should_sample = True
                elif move_count % sample_rate == 0:
                    should_sample = True
                
                if should_sample:
                    encoded = encoder.encode_board(board)
                    positions.append(encoded)
                    
                    if engine:
                        eval_score = get_stockfish_eval(board, engine, stockfish_depth, stockfish_time)
                    else:
                        eval_score = get_material_eval(board)
                    
                    evaluations.append(eval_score)
        
        return np.array(positions), np.array(evaluations)
    
    def parse_pgn_with_stockfish(url, max_games=5000):
        print(f"\nDownloading PGN from: {url}")
        
        is_zst = url.endswith('.zst')
        
        encoder = BoardEncoder()
        positions = []
        evaluations = []
        game_count = 0
        skipped_games = 0
        
        if is_zst:
            import zstandard as zstd
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            dctx = zstd.ZstdDecompressor()
            
            with dctx.stream_reader(response.raw) as reader:
                buffer = ""
                chunk_size = 2 * 1024 * 1024
                
                pbar = tqdm(total=max_games, desc="Games processed")
                
                while game_count < max_games:
                    chunk = reader.read(chunk_size)
                    if not chunk:
                        break
                    
                    buffer += chunk.decode('utf-8', errors='ignore')
                    
                    while game_count < max_games:
                        pgn_io = io.StringIO(buffer)
                        game = chess.pgn.read_game(pgn_io)
                        
                        if game is None:
                            break
                        
                        buffer = buffer[pgn_io.tell():]
                        
                        result = game.headers.get("Result", "*")
                        if result == "*":
                            skipped_games += 1
                            continue
                        
                        try:
                            white_elo = int(game.headers.get("WhiteElo", "0"))
                            black_elo = int(game.headers.get("BlackElo", "0"))
                            
                            if white_elo < min_elo or black_elo < min_elo:
                                skipped_games += 1
                                continue
                        except (ValueError, TypeError):
                            skipped_games += 1
                            continue
                        
                        board = game.board()
                        move_count = 0
                        
                        for move in game.mainline_moves():
                            board.push(move)
                            move_count += 1
                            
                            if move_count > 10 and move_count % sample_rate == 0:
                                encoded_position = encoder.encode_board(board)
                                positions.append(encoded_position)
                                
                                if engine:
                                    eval_score = get_stockfish_eval(board, engine, stockfish_depth, stockfish_time)
                                else:
                                    eval_score = get_material_eval(board)
                                
                                evaluations.append(eval_score)
                        
                        game_count += 1
                        pbar.update(1)
                
                pbar.close()
        else:
            response = requests.get(url)
            response.raise_for_status()
            
            pgn_content = response.content.decode('utf-8', errors='ignore')
            pgn_io = io.StringIO(pgn_content)
            
            print(f"Processing games with Stockfish (target: {max_games} games, min ELO: {min_elo})...")
            pbar = tqdm(total=max_games, desc="Games processed")
            
            while game_count < max_games:
                game = chess.pgn.read_game(pgn_io)
                if game is None:
                    break
                
                result = game.headers.get("Result", "*")
                if result == "*":
                    skipped_games += 1
                    continue
                
                try:
                    white_elo = int(game.headers.get("WhiteElo", "0"))
                    black_elo = int(game.headers.get("BlackElo", "0"))
                    
                    if white_elo < min_elo or black_elo < min_elo:
                        skipped_games += 1
                        continue
                except (ValueError, TypeError):
                    skipped_games += 1
                    continue
                
                board = game.board()
                move_count = 0
                
                for move in game.mainline_moves():
                    board.push(move)
                    move_count += 1
                    
                    if move_count <= 15:

                        should_sample = True
                    elif move_count % sample_rate == 0:

                        should_sample = True
                    
                    if should_sample:
                        encoded_position = encoder.encode_board(board)
                        positions.append(encoded_position)
                        
                        if engine:
                            eval_score = get_stockfish_eval(board, engine, stockfish_depth, stockfish_time)
                        else:
                            eval_score = get_material_eval(board)
                        
                        evaluations.append(eval_score)
                
                game_count += 1
                pbar.update(1)
            
            pbar.close()
        
        print(f"\nProcessed: {game_count} games (skipped {skipped_games} low-rated games)")
        print(f"Total positions: {len(positions)}")
        return np.array(positions), np.array(evaluations)
    

    if use_pgn and pgn_url:
        positions, evaluations = parse_pgn_with_stockfish(pgn_url, max_games=max_games)
    else:
        positions, evaluations = generate_sample_data_with_stockfish(num_samples)
    
    if engine:
        engine.quit()
        print("Stockfish engine closed")
    
    validation_split = 0.2
    num_val = int(len(positions) * validation_split)
    indices = np.random.permutation(len(positions))
    
    train_positions = positions[indices[num_val:]]
    train_evals = evaluations[indices[num_val:]]
    val_positions = positions[indices[:num_val]]
    val_evals = evaluations[indices[:num_val]]
    
    print(f"\nTraining samples: {len(train_positions)}")
    print(f"Validation samples: {len(val_positions)}")
    
    train_dataset = ChessDataset(train_positions, train_evals)
    val_dataset = ChessDataset(val_positions, val_evals)
    

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    

    model = ChessEvaluationNet().to(device)

    if continue_from:
        model_path = f"/models/{continue_from}"
        if os.path.exists(model_path):
            try:
                model.load_state_dict(torch.load(model_path, map_location=device))
                print(f"Loaded existing model from: {model_path}")
            except Exception as e:
                print(f"Could not load model from {model_path}: {e}")
        else:
            print(f"Model not found at {model_path}")
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.MSELoss()

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_positions, batch_evals in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            batch_positions = batch_positions.to(device, non_blocking=True)
            batch_evals = batch_evals.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    predictions = model(batch_positions)
                    loss = criterion(predictions, batch_evals)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                predictions = model(batch_positions)
                loss = criterion(predictions, batch_evals)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_positions, batch_evals in val_loader:
                batch_positions = batch_positions.to(device, non_blocking=True)
                batch_evals = batch_evals.to(device, non_blocking=True)
                
                if scaler is not None:
                    with torch.amp.autocast('cuda'):
                        predictions = model(batch_positions)
                        loss = criterion(predictions, batch_evals)
                else:
                    predictions = model(batch_positions)
                    loss = criterion(predictions, batch_evals)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        

        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        if new_lr != old_lr:
            print(f"  Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        current_lr = optimizer.param_groups[0]['lr']
        

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), '/models/model_best.pt')
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter} epoch(s)")
        
        if patience_counter >= early_stopping_patience:
            print(f"  No improvement for {early_stopping_patience} consecutive epochs")
            break
    
    torch.save(model.state_dict(), '/models/model.pt')
    volume.commit()
    
    print(f"Best validation loss: {best_val_loss:.4f}")
    return {
        "best_val_loss": best_val_loss,
        "training_samples": len(train_positions),
        "epochs_completed": epoch + 1,
    }


@app.local_entrypoint()
def main(
    samples: int = 20000,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 0.001,
    use_pgn: bool = False,
    pgn_url: str = None,
    max_games: int = 10000,
    stockfish_depth: int = 15,
    stockfish_time: float = 0.05,
    continue_from: str = None,
    min_elo: int = 1800,
    early_stopping_patience: int = 10,
    num_workers: int = 4,
    sample_rate: int = 3,
):
    result = train_chess_model.remote(
        num_samples=samples,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        use_pgn=use_pgn,
        pgn_url=pgn_url,
        max_games=max_games,
        stockfish_depth=stockfish_depth,
        stockfish_time=stockfish_time,
        continue_from=continue_from,
        min_elo=min_elo,
        early_stopping_patience=early_stopping_patience,
        num_workers=num_workers,
        sample_rate=sample_rate,
    )
    print(f"Results: {result}")