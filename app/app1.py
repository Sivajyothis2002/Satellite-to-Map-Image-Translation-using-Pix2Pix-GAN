import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_opening

# Assuming the trained generator model is loaded here
import torch
from unet import UNet  # Ensure this is the correct filename

# 1. Set device first!
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load generator checkpoint
checkpoint_path = r"E:\Amrita Vishwa Vidyapeetham\sem 2\Deep learning\project\NEW_PROJECT\dl final\Satellite-to-Map-Image-Translation-using-Pix2Pix-GAN\models\best_generator_by_ssim (2).pth"
checkpoint = torch.load(checkpoint_path, map_location=device)

# 3. Initialize and load the model
gen = UNet().to(device)
gen.load_state_dict(checkpoint)
gen.eval()


# Define transformation for input image
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

# Function to create water mask
from scipy.ndimage import binary_opening, label

def remove_small_components(mask, min_size=500):
    """Remove small connected components from a binary mask."""
    labeled_mask, num_features = label(mask)
    cleaned_mask = np.zeros_like(mask)
    for i in range(1, num_features + 1):
        if np.sum(labeled_mask == i) >= min_size:
            cleaned_mask[labeled_mask == i] = 1
    return cleaned_mask

def create_water_mask(image_np):
    blue_mask = (image_np[:, :, 2] > 150) & \
                (image_np[:, :, 2] > image_np[:, :, 0]) & \
                (image_np[:, :, 2] > image_np[:, :, 1])
    
    binary_mask = blue_mask.astype(np.uint8)
    
    # Morphological cleaning
    cleaned_mask = binary_opening(binary_mask, structure=np.ones((3, 3)))
    cleaned_mask = remove_small_components(cleaned_mask, min_size=500)

    water_pixels = np.sum(cleaned_mask)
    total_pixels = image_np.shape[0] * image_np.shape[1]
    percentage = (water_pixels / total_pixels) * 100
    if percentage < 1.0:
        percentage = 0

    # Convert to 255 mask for display
    display_mask = np.ones_like(binary_mask, dtype=np.uint8) * 255
    display_mask[cleaned_mask == 1] = 0
    return display_mask, percentage

def create_vegetation_mask(image_np):
    green_mask = (image_np[:, :, 1] > 150) & \
                 (image_np[:, :, 1] > image_np[:, :, 0]) & \
                 (image_np[:, :, 1] > image_np[:, :, 2])
    
    binary_mask = green_mask.astype(np.uint8)

    # Morphological cleaning
    cleaned_mask = binary_opening(binary_mask, structure=np.ones((3, 3)))
    cleaned_mask = remove_small_components(cleaned_mask, min_size=500)

    vegetation_pixels = np.sum(cleaned_mask)
    total_pixels = image_np.shape[0] * image_np.shape[1]
    percentage = (vegetation_pixels / total_pixels) * 100
    if percentage < 1.0:
        percentage = 0

    # Convert to 255 mask for display
    display_mask = np.ones_like(binary_mask, dtype=np.uint8) * 255
    display_mask[cleaned_mask == 1] = 0
    return display_mask, percentage


# --- Adjust percentages for terrain classification ---
def adjust_percentages_for_zero_water(water_percentage, vegetation_percentage=0):
    percentages = {
        "Water": water_percentage,
        "Vegetation": vegetation_percentage,
        "Urban": 100 - water_percentage - vegetation_percentage, 
        "Forest": 0,
        "Barren": 0
    }
    return percentages

def classify_composite_terrain(percentages):
    # When water percentage is very low (less than 10%)
    if percentages["Water"] < 10:
        if percentages["Urban"] > 50:
            return "Highly Urbanized Area"  # Mostly urban with very little water
        elif percentages["Vegetation"] > 50:  # Change Agriculture to Vegetation
            return "Vegetation Area with Limited Water"  # Vegetation area but water is scarce
        else:
            return "Barren or Dry Area"  # Areas that are dry, arid, and lack significant water

    # Urban + Water combinations
    elif percentages["Urban"] > 70 and percentages["Water"] < 10:
        return "Highly Urbanized Area"  # Dense urban area with minimal water
    elif percentages["Water"] > 60 and percentages["Urban"] > 10:
        return "Waterfront Urban Area"
    elif percentages["Water"] > 80 and percentages["Urban"] < 10:
        return "Coastal Urban Zone"
    elif percentages["Water"] > 30 and percentages["Urban"] > 20:
        return "Urban Wetlands"  # A balance of urban development and wetland areas
    elif percentages["Water"] > 10 and percentages["Urban"] > 10 and percentages["Water"] < 40:
        return "Urban Area with Water Features"  # Urban area with some water bodies, but still mainly urban

    # Water + Vegetation combinations
    elif percentages["Water"] > 40 and percentages["Vegetation"] > 30:  # Change Agriculture to Vegetation
        return "Vegetation Wetlands"  # Wetland areas used for vegetation with significant water presence
    elif percentages["Water"] > 30 and percentages["Vegetation"] > 50:  # Change Agriculture to Vegetation
        return "Water-rich Vegetation Area"  # Vegetation area with lots of water bodies (e.g., irrigation)
    elif percentages["Water"] > 10 and percentages["Vegetation"] > 30 and percentages["Water"] < 40:  # Change Agriculture to Vegetation
        return "Transitional Vegetation Area"  # A vegetation area with moderate water presence

    # New Urban + Vegetation + Water < 20 combination
    elif percentages["Urban"] > 30 and percentages["Vegetation"] > 30 and percentages["Water"] < 20:
        return "Urban Vegetation Area with Limited Water"  # Urban areas with vegetation but limited water resources

    # New Urban + Vegetation + No Water combination (Water = 0)
    elif percentages["Urban"] > 30 and percentages["Vegetation"] > 20 and percentages["Water"] == 0:
        return "Urban Vegetation Area with No Water"  # Urban areas with vegetation but no water resources

    # New Urban + Vegetation + Water > 20 combination (focusing on water features)
    elif percentages["Urban"] > 30 and percentages["Vegetation"] > 30 and percentages["Water"] > 20:
        return "Urban Vegetation Area with Water Features"  # Urban areas that integrate vegetation and water bodies (e.g., parks, green roofs)

    # Water + Forest combinations
    elif percentages["Water"] > 40 and percentages["Forest"] > 30:
        return "Forested River Area"  # Forested areas near or around rivers and water bodies

    # Water + Barren combinations
    elif percentages["Water"] > 40 and percentages["Barren"] > 30:
        return "Desert with Water Bodies"  # A barren, dry area with a few water bodies (e.g., desert lakes)

    # Default classifications
    elif percentages["Forest"] > 60:
        return "Dense Forest Area"  # A densely forested area
    else:
        return "Mixed Terrain"

# Function for generating water insights
def water_insight_recommendation(terrain_type, water_percentage):
    recommendations = []

    # Highly Urbanized Area (low water)
    if "Highly Urbanized Area" in terrain_type:
        recommendations.append("🧠 Insight: The area is primarily urbanized with very little water.")
        recommendations.append("⚠️ Suggestion: Monitor urban heat islands and water scarcity issues.")
        recommendations.append("💧 Water Solution: Implement water-saving infrastructure, like water recycling.")

    # Agricultural Area with Limited Water (low water)
    elif "Vegetation Area with Limited Water" in terrain_type:
        recommendations.append("🧠 Insight: The area is primarily vegetation with limited water availability.")
        recommendations.append("⚠️ Suggestion: Assess the vegetation's water needs and optimize water usage.")
        recommendations.append("💧 Water Solution: Implement water-saving irrigation systems (e.g., drip irrigation) to prevent vegetation stress.")

    # Barren or Dry Area (low water)
    elif "Barren or Dry Area" in terrain_type:
        recommendations.append("🧠 Insight: The area is barren or dry with minimal water presence.")
        recommendations.append("⚠️ Suggestion: Examine for desertification or arid conditions.")
        recommendations.append("💧 Water Solution: Consider water harvesting or underground water storage systems.")

    # Urban + Water combinations
    elif "Waterfront Urban Area" in terrain_type:
        if water_percentage > 70:
            recommendations.append("🧠 Insight: The area is an urban zone with a significant presence of water bodies.")
            recommendations.append("✅ Suggestion: Develop flood-resilient urban infrastructure.")
            recommendations.append("💧 Water Solution: Enhance flood mitigation systems and coastal protection.")
        elif water_percentage < 30:
            recommendations.append("🧠 Insight: The area is urban with minimal water presence.")
            recommendations.append("⚠️ Suggestion: Assess urban expansion and drought conditions.")
            recommendations.append("💧 Water Solution: Increase water conservation and stormwater management.")
    if "Coastal Urban Zone" in terrain_type:
        if water_percentage > 70:
            recommendations.append("🧠 Insight: This coastal urban area is dominated by water bodies.")
            recommendations.append("✅ Suggestion: Design urban development to withstand flooding and sea level rise.")
            recommendations.append("🌊 Action: Invest in sea walls, elevated infrastructure, and early warning systems.")
        elif 40 <= water_percentage <= 70:
            recommendations.append("🧠 Insight: The area has a balanced mix of urban land and water features.")
            recommendations.append("✅ Suggestion: Monitor land-water interface for erosion and urban runoff.")
            recommendations.append("🌿 Action: Integrate green infrastructure to buffer stormwater impacts.")
        else:
            recommendations.append("🧠 Insight: Urban area is close to coastal waters but not dominated by them.")
            recommendations.append("✅ Suggestion: Ensure future urban expansion considers water proximity risks.")
            recommendations.append("📐 Action: Use zoning regulations to limit development near vulnerable shorelines.")


    # Urban Wetlands (moderate water)
    elif "Urban Wetlands" in terrain_type:
        recommendations.append("🧠 Insight: The area contains urban development with nearby wetlands.")
        recommendations.append("⚠️ Suggestion: Ensure wetlands are preserved for natural water filtration.")
        recommendations.append("💧 Water Solution: Restore wetland areas to improve flood control and water quality.")


    # Urban Vegetation Area with Limited Water (Urban + Vegetation + Water < 20)
    if "Urban Vegetation Area with Limited Water" in terrain_type:
        recommendations.append("🧠 Insight: The area is urbanized with significant vegetation but limited water resources.")
        recommendations.append("⚠️ Suggestion: Assess urban planning to ensure sufficient green spaces, and consider water conservation strategies for vegetation.")
        recommendations.append("💧 Water Solution: Implement water-efficient irrigation systems like drip irrigation, and explore rainwater harvesting to support vegetation.")

    # Urban Vegetation Area with No Water (Urban + Vegetation + Water == 0)
    elif "Urban Vegetation Area with No Water" in terrain_type:
        recommendations.append("🧠 Insight: The area has urban development and vegetation, but no available water resources.")
        recommendations.append("⚠️ Suggestion: Focus on sustainable urban design to integrate natural vegetation without relying on water resources.")
        recommendations.append("💧 Water Solution: Use drought-resistant plants and xeriscaping techniques to minimize water usage, and consider implementing green infrastructure like green roofs or walls.")

    # Urban Vegetation Area with Water Features (Urban + Vegetation + Water > 20)
    elif "Urban Vegetation Area with Water Features" in terrain_type:
        recommendations.append("🧠 Insight: The area has urban development, abundant vegetation, and accessible water features like ponds, lakes, or canals.")
        recommendations.append("⚠️ Suggestion: Promote sustainable management of water features and green spaces to maintain ecosystem health in urban settings.")
        recommendations.append("💧 Water Solution: Consider eco-friendly water management practices, such as natural filtration systems for water features and implementing water-efficient irrigation for the surrounding vegetation.")


    # Agricultural Wetlands (moderate water)
    elif "Vegetation Wetlands" in terrain_type:
        recommendations.append("🧠 Insight: The area contains wetlands that support vegetation growth.")
        recommendations.append("✅ Suggestion: Ensure wetlands are protected and maintained for natural water retention.")
        recommendations.append("💧 Water Solution: Restore wetland areas to maintain water balance and support vegetation growth.")

    # Forested River Area (high water)
    elif "Forested River Area" in terrain_type:
        recommendations.append("🧠 Insight: The area consists of forests near rivers or water bodies.")
        if water_percentage > 60:
            recommendations.append("✅ Suggestion: Protect riparian zones to prevent erosion and preserve biodiversity.")
            recommendations.append("💧 Water Solution: Monitor water quality and prevent illegal logging in these areas.")
        else:
            recommendations.append("⚠️ Suggestion: Deforestation could reduce water retention in the area.")
            recommendations.append("💧 Water Solution: Reforest riparian buffers to restore water retention capacity.")

    # Desert with Water Bodies (high water but barren)
    elif "Desert with Water Bodies" in terrain_type:
        recommendations.append("🧠 Insight: The area is desert-like but has a few water bodies.")
        recommendations.append("⚠️ Suggestion: Examine water evaporation rates and loss of water resources.")
        recommendations.append("💧 Water Solution: Explore underground water storage or use rainwater harvesting.")

    # Dense Forest Area (high water)
    elif "Dense Forest Area" in terrain_type:
        recommendations.append("🧠 Insight: The area is dense forest with good natural water retention.")
        recommendations.append("✅ Suggestion: Maintain forest cover to preserve natural water cycles.")
        recommendations.append("💧 Water Solution: Promote reforestation projects in drier zones to enhance water retention.")

    # Mixed Terrain
    elif "Mixed Terrain" in terrain_type:
        recommendations.append("🧠 Insight: The area features a mix of different terrain types.")
        recommendations.append("⚠️ Suggestion: Field inspection is needed for more detailed analysis.")
        recommendations.append("💧 Water Solution: Use terrain-specific water strategies, focusing on key terrain features.")

    # Alerts for extreme water percentages
    if water_percentage > 80:
        recommendations.append("🌊 Alert: Very high water levels—watch for flooding or waterlogging in low-lying areas.")
    elif water_percentage < 10:
        recommendations.append("🚨 Alert: Very low water levels—this may indicate drought, arid zone, or water scarcity.")
    
    return recommendations

