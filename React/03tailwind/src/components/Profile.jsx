import React, { useContext } from "react";
import userContext from "../Contexts/userContext";

function Profile(){
    const {user}=useContext(userContext)
    if(!user)return (
        <h1>NOT LOGGED IN</h1>
    )

    return(
        <div>
        
        <h1>Profile : {user.username} </h1>


        </div>

        
    )
}

export default Profile