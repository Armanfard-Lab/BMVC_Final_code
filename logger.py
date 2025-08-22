import os
import logging

def get_logger(save_path, dataset_name):
    try:
        os.makedirs(save_path, exist_ok=True) 
    except OSError as e:
        print(f"Error creating directory {save_path}: {e}")
        raise 

    txt_path = os.path.join(save_path, f"{dataset_name}.log") 

    # Set up the logger
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    root_logger.setLevel(logging.WARNING)
    
    logger = logging.getLogger('test')
    formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
                                  datefmt='%y-%m-%d %H:%M:%S')
    
    logger.setLevel(logging.INFO)

    try:
        file_handler = logging.FileHandler(txt_path, mode='a')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Error setting up file handler: {e}")
        raise 

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

def save_args_to_file(args):
    save_path = args.save_path
    param_file = os.path.join(save_path, "parameters.txt")

    try:
        with open(param_file, "w") as f:
            for arg, value in vars(args).items():
                f.write(f"{arg}: {value}\n")
    except Exception as e:
        print(f"Error saving parameters to file: {e}")
        raise